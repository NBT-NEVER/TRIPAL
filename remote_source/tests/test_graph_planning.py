# -*- coding: utf-8 -*-
"""
开发者: NBT
开发时间: 2026-11-26
文件名: test_graph_planning.py
功能说明: 验证图PPO训练、冻结动作和共享充电接口的规划时序
版本号：2.0
"""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from config import build_config
from src.algorithms.graph_ppo import Action, GraphPPOAllocator, episode_reward
from src.algorithms.hierarchical import HierarchicalPlanningAlgorithm
from src.algorithms.rendezvous import RendezvousPlanner, Sortie
from src.algorithms.rolling_policy import RollingPolicy
from src.models import ChromosomeGene, Point, RoadEdge, SearchCell, UAVState, UGVState, UnifiedChromosome
from src.planning import AirPathPlanner, RoadNetwork
from src.problem_model import EnergyServices, PlanningInput, PlanningModel, SCOUT_KIND, ScenarioObservation, selected_objectives
from tests.test_system import StructuralEnergyEstimator


class GraphPlanningTests(unittest.TestCase):
    def setUp(self):
        config = build_config(rolling_time_limit_s=2, rolling_alns_iterations=3, alns_destroy_fraction=.7)
        point = Point(0, 0)
        model = PlanningModel(RoadNetwork({"A": point}, []), AirPathPlanner([], 0), StructuralEnergyEstimator(), config)
        self.problem = PlanningInput(
            UnifiedChromosome(()),
            ScenarioObservation("共享接口", tuple(SearchCell(f"T{i}", Point(i / 100, .01), 1,
                                                         "point_search") for i in range(1, 4)), frozenset()),
            tuple(UAVState(f"UAV-{i}", point, 95, landed_on_ugv_id="UGV-1") for i in (1, 2)),
            (UGVState("UGV-1", "A"),), EnergyServices(model.energy),
            selected_objectives(config), model, 1, "initial",
        )

    def test_mask_training_and_checkpoint(self):
        problem = self.problem
        algorithm = HierarchicalPlanningAlgorithm(problem.model.config)
        policy = algorithm.policy
        candidate = Action(problem.uavs[0], problem.scenario.cells[0], problem.ugvs[0], "A", 1, 30, 1, True)
        self.assertEqual(policy.choose(problem.model, [replace(candidate, feasible=False, cost=-99), candidate]), 1)
        policy.decisions = []
        plan = algorithm.solve(problem)
        self.assertFalse(plan.unassigned_task_ids)
        self.assertEqual(len(policy.decisions), len(problem.scenario.cells))
        before = policy.policy.actor[-1].weight.detach().clone()
        loss = policy.update([(policy.decisions, plan, problem)], torch.optim.Adam(policy.policy.parameters()), epochs=2)
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertFalse(torch.equal(before, policy.policy.actor[-1].weight))
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "policy.pt"
            torch.save(policy.policy.state_dict(), checkpoint)
            loaded = GraphPPOAllocator(15, checkpoint)
            self.assertTrue(loaded.loaded)
            self.assertTrue(torch.equal(policy.policy.actor[-1].weight, loaded.policy.actor[-1].weight))

    @unittest.skipUnless(torch.cuda.is_available(), "当前环境无 CUDA")
    def test_cuda_policy_updates_and_cpu_checkpoint_loading(self):
        problem = self.problem
        algorithm = HierarchicalPlanningAlgorithm(problem.model.config, policy_device="cuda")
        graph = algorithm.policy
        graph.decisions = []
        plan = algorithm.solve(problem)
        self.assertTrue(graph.decisions[0].mask.is_cuda)
        optimizer = torch.optim.Adam(graph.policy.parameters())
        loss = graph.update([(graph.decisions, plan, problem)], optimizer, epochs=1)
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertTrue(all(state["exp_avg"].is_cuda for state in optimizer.state.values()))
        rolling = RollingPolicy(7, stage=2, training=True, device="cuda")
        rolling.order("operator", [(1.0, 0.0), (0.0, 1.0)])
        self.assertEqual(rolling.update(0, .5), 1)
        self.assertTrue(all(state["exp_avg"].is_cuda for state in rolling.optimizer.state.values()))
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "policy.pt"
            torch.save(graph.policy.state_dict(), checkpoint)
            cpu_graph = GraphPPOAllocator(15, checkpoint)
            self.assertTrue(torch.equal(cpu_graph.policy.actor[-1].weight, graph.policy.actor[-1].weight.cpu()))
            rolling.save(checkpoint)
            self.assertTrue(RollingPolicy(7, str(checkpoint)).enabled("operator"))

    def test_shared_charger_is_rechecked_after_trial_insertion(self):
        planner = RendezvousPlanner(self.problem)
        root = planner.root()
        first = planner.options(root, Sortie("UAV-1", ("T1",)))[0]
        alone = planner.options(root, Sortie("UAV-2", ("T2",)))[0]
        joint = planner.options(first.state, Sortie("UAV-2", ("T2",)))[0]
        first_charge, second_charge = [g for g in joint.state.genes if g.action == "charge"]
        self.assertGreaterEqual(second_charge.start_time_min, first_charge.end_time_min)
        self.assertGreater(joint.wait_min, alone.wait_min)
        self.assertTrue(all(g.charge_target_wh < planner.config.uav_capacity_wh(g.uav_id)
                            for g in (first_charge, second_charge)))

    def test_rolling_preserves_committed_action_and_prioritizes_recovery(self):
        problem = self.problem
        frozen = ChromosomeGene("running", "COMMITTED", "point_search", "UAV-1", "UGV-1", 3,
                                "execute", target_node="A", end_time_min=2, committed=True)
        aircraft = replace(problem.uavs[0], airborne=True, landed_on_ugv_id=None, available_time_min=2, battery_wh=140)
        rolling = replace(problem, individual=UnifiedChromosome((frozen,)), uavs=(aircraft, problem.uavs[1]),
                          round_index=2, phase="rolling", forced_recovery_uav_ids=frozenset({"UAV-1"}))
        algorithm = HierarchicalPlanningAlgorithm(problem.model.config)
        plan = algorithm.solve(rolling)
        problem.model.validate_individual(plan, list(rolling.uavs), list(problem.ugvs), list(problem.scenario.cells))
        self.assertEqual(plan.genes[0], frozen)
        self.assertEqual(next(g.action for g in plan.genes[1:] if g.uav_id == "UAV-1"), "recover")
        self.assertTrue(algorithm.alns_history)
        self.assertGreater(algorithm.repair_statistics["lookahead_checks"], 0)

    def test_reward_tracks_search_time_without_penalizing_late_recovery(self):
        algorithm = HierarchicalPlanningAlgorithm(self.problem.model.config)
        plan = algorithm.solve(self.problem)
        later = UnifiedChromosome(tuple(replace(g, end_time_min=g.end_time_min + 10)
                                        if g.action == "recover" else g for g in plan.genes))
        slower_search = UnifiedChromosome(tuple(replace(g, end_time_min=g.end_time_min + 10)
                                                if g.action == "execute" else g for g in plan.genes))
        reward = episode_reward(plan, self.problem)
        self.assertAlmostEqual(reward, episode_reward(later, self.problem))
        self.assertGreater(reward, episode_reward(slower_search, self.problem))

    def test_active_rolling_operator_policy_receives_window_and_learns(self):
        problem = self.problem
        algorithm = HierarchicalPlanningAlgorithm(problem.model.config)
        plan = algorithm.solve(problem)
        rolling = replace(problem, individual=plan, phase="rolling", round_index=2)
        algorithm.rolling_policy = RollingPolicy(7, stage=2, training=True)
        algorithm.solve(rolling)
        self.assertIn("operator", algorithm.rolling_policy.trained)
        self.assertGreater(algorithm.rolling_policy.updates["operator"], 0)

    def test_rolling_policy_prunes_insertions_before_exact_check(self):
        problem = self.problem
        algorithm = HierarchicalPlanningAlgorithm(problem.model.config)
        algorithm.rolling_policy = RollingPolicy(7, stage=3, training=True)
        planner = RendezvousPlanner(problem)
        root = planner.root()
        partial = planner.options(root, Sortie("UAV-1", ("T1",)))[0].state
        options = algorithm._insertions(planner, root, partial, "T2", {"T1", "T2"})
        self.assertTrue(options)
        self.assertGreater(planner.insertion_candidates, planner.insertion_exact)
        self.assertEqual(algorithm.rolling_policy.update(0, .5), 1)
        self.assertIn("insertion", algorithm.rolling_policy.trained)
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "rolling.pt"
            algorithm.rolling_policy.save(checkpoint)
            self.assertTrue(RollingPolicy(8, str(checkpoint), stage=3).enabled("insertion"))

    def test_optional_scout_can_precede_vehicle_without_consuming_search(self):
        problem = self.problem
        nodes = {"A": Point(0, 0), "B": Point(.05, 0), "C": Point(.1, 0), "D": Point(1, 0)}
        roads = [RoadEdge("A", "B", 30), RoadEdge("B", "C", 1),
                 RoadEdge("A", "D", 16), RoadEdge("D", "C", 16)]
        config = replace(problem.model.config, ugv_speed_kmh=20)
        model = PlanningModel(RoadNetwork(nodes, roads), AirPathPlanner([], 0), problem.energy.uav, config)
        aircraft = replace(problem.uavs[0], battery_wh=280)
        problem = replace(problem, model=model, uavs=(aircraft,),
                          scenario=replace(problem.scenario, cells=(problem.scenario.cells[0],)))
        planner = RendezvousPlanner(problem)
        root = planner.root()
        base = planner.option_at(root, Sortie(aircraft.uav_id, ("T1",), "UGV-1", "C")).state
        algorithm = HierarchicalPlanningAlgorithm(config)
        result = algorithm._scout_route(planner, root, base)
        scouts = [g for g in result.genes if g.task_type == SCOUT_KIND]
        self.assertEqual(len(scouts), 1)
        self.assertEqual(scouts[0].target_edge, ("B", "C"))
        self.assertLess(scouts[0].end_time_min, next(g.start_time_min for g in result.genes if g.action == "drive"))
        self.assertFalse(planner.individual(result, algorithm.name).unassigned_task_ids)
        self.assertFalse(planner.road.known_blocked)
