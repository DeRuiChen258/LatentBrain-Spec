"""Natural Language Instruction Clarification & Dual-Mode Execution Planner.

Implements the user's explicit two-stage instruction understanding architecture:
  1. Clarify BOTH **Terrain (`terrain_type`)** and **Instruction Intent/Target (`subtasks`)**
     BEFORE initiating any physical motion.
  2. Emit an explicit **Visual Confirmation Requirement (`visual_target`)** to be verified
     by egocentric RGB-D perception before action dispatch.
  3. Explicitly route into ONE of TWO execution modes:
       - `CASE_1_DIRECT_SKILL`:
           Standard/single terrain + standard single action -> confirm visual state ->
           directly invoke the verified pre-written controller in `Action_research` / `Visual`.
       - `CASE_2_COMPLEX_COMPOSED`:
           Complex/rough terrain OR multi-step compound / parallel instruction -> clarify
           terrain & goals + confirm visual scene -> compose actions dynamically ON TOP OF
           `Action_research/MPC/Low_Level_balance` (`SkillScheduler` + `SkillComposer` +
           `ResidualCompensator` + `ppo_v2` + World Model latent CEM/MPPI).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .encoder import LanguageEncoder

DEFAULT_TASKS_YAML = Path(__file__).resolve().parents[1] / "configs" / "tasks.yaml"

CASE_1_DIRECT_SKILL = "CASE_1_DIRECT_SKILL"
CASE_2_COMPLEX_COMPOSED = "CASE_2_COMPLEX_COMPOSED"

# Domain cue patterns reinforcing dense BGE-small-zh-v1.5 cosine similarity
SKILL_CUE_PATTERNS: dict[str, list[str]] = {
    "pick_cup": [
        r"水杯", r"杯子", r"拿起", r"端起", r"抓.*杯", r"拿.*杯", r"取.*杯", r"拿水",
        r"\bcup\b", r"\bmug\b", r"\bpick\s*up\b", r"\bgrasp\b", r"\bgrab\b",
    ],
    "stairs": [
        r"上下楼", r"上楼", r"下楼", r"楼梯", r"台阶", r"爬楼", r"登楼",
        r"\bstairs?\b", r"\bstaircase\b", r"\bsteps?\b", r"\bclimb\b",
    ],
    "enter_room": [
        r"进.*房", r"进入房", r"进屋", r"进门", r"穿.*门", r"门口", r"室内", r"房间",
        r"\benter\b.*\broom\b", r"\broom\b", r"\bdoor(way)?\b", r"\binside\b",
    ],
    "jump_obstacle": [
        r"跳.*障", r"跳过", r"跃过", r"跨过", r"栏杆", r"跨栏", r"跳过去", r"越过.*障",
        r"\bjump\s+over\b", r"\bleap\s+over\b", r"\bhurdle\b", r"\bvault\b",
    ],
    "jump_vertical": [
        r"原地跳", r"屈膝跳", r"跳一下", r"起跳", r"向上跳", r"垂直跳", r"跳起来",
        r"\bvertical\s+jump\b", r"\bjump\s+up\b", r"\bjump\s+in\s+place\b",
    ],
    "avoid_obstacle": [
        r"避障", r"绕过", r"避开", r"柱子", r"绕桩", r"蛇形", r"绿色", r"目标点",
        r"\bavoid\b", r"\bslalom\b", r"\bpillar\b", r"\bnavigate\b",
    ],
    "wave_stand": [
        r"挥手", r"挥挥手", r"打招呼", r"招手", r"致意",
        r"\bwave\b", r"\bgreet\b", r"\bhello\b",
    ],
    "stand_hold": [
        r"原地站", r"站稳", r"站好", r"停下", r"别动", r"保持站立", r"保持平衡",
        r"\bstand\s+still\b", r"\bhold\s+stance\b", r"\bstop\b",
    ],
    "walk_forward": [
        r"往前走", r"向前走", r"直走", r"走几步", r"平地.*走", r"步行", r"散步", r"走过去",
        r"\bwalk\s+forward\b", r"\bmove\s+forward\b", r"\bwalk\b",
    ],
    "run_forward": [
        r"跑步", r"小跑", r"奔跑", r"快跑", r"跑过去", r"跑一段", r"跑起来",
        r"\brun\b", r"\bjog\b", r"\bsprint\b",
    ],
    "turn_in_place": [
        r"左转", r"右转", r"转弯", r"转身", r"掉头", r"转向",
        r"\bturn\s+(left|right|around)\b", r"\bturn\b",
    ],
    "complex_terrain": [
        r"复杂地形", r"崎岖", r"斜坡", r"坡道", r"凹凸", r"起伏", r"不平", r"综合地形", r"野外", r"碎石",
        r"\bcomplex\s+terrain\b", r"\brough\s+terrain\b", r"\bslope\b", r"\bramp\b", r"\buneven\b", r"\birregular\b",
    ],
}

# Explicit terrain cue patterns for Stage-1 Terrain Clarification
TERRAIN_CUE_PATTERNS: dict[str, list[str]] = {
    "complex_rough": [
        r"复杂地形", r"崎岖", r"斜坡", r"坡道", r"凹凸", r"起伏", r"不平", r"综合地形",
        r"\bcomplex\s+terrain\b", r"\brough\b", r"\bslope\b", r"\bramp\b", r"\buneven\b", r"\birregular\b",
    ],
    "stairs": [r"楼梯", r"台阶", r"上楼", r"下楼", r"上下楼", r"\bstairs?\b", r"\bstaircase\b"],
    "table_cup": [r"桌", r"水杯", r"杯子", r"\btable\b", r"\bcup\b", r"\bmug\b"],
    "doorway_room": [r"房间", r"门口", r"进门", r"进屋", r"室内", r"\broom\b", r"\bdoor(way)?\b"],
    "low_obstacle": [r"栏杆", r"跨栏", r"障碍栏", r"跳.*障", r"跳过", r"\bhurdle\b", r"\bjump\s+over\b"],
    "pillars": [r"柱子", r"绕桩", r"避障", r"绕过", r"\bpillar", r"\bslalom\b"],
    "flat": [r"平地", r"平坦", r"原地", r"\bflat\b", r"\bin\s+place\b"],
}

# Parallel action cues (e.g., "边走边挥手", "边跑边打招呼", "walk while waving") -> Case 2 composition!
PARALLEL_WAVE_REGEX = re.compile(
    r"(?:边.*?(?:走|步|行|跑|转|前进|移动).*?边.*?(?:挥手|打招呼|招手|致意)|"
    r"(?:走|步|行|跑|转|前进|移动).*?(?:同时|一边).*?(?:挥手|打招呼|招手|致意)|"
    r"(?:walk|run|jog|turn).*?(?:while|and)\s+(?:wav|greet))",
    flags=re.IGNORECASE,
)

# Clause splitters for compound multi-step instructions
CLAUSE_SPLIT_REGEX = re.compile(
    r"(?:然后|接着|之后|随后|最后|并且|再去|再把|再|；|;|。|,\s*and\s+finally\b|\band\s+finally\b|,\s*finally\b|\bfinally\b|,\s*then\b|\band\s+then\b|\bafter\s+that\b|\bthen\b)",
    flags=re.IGNORECASE,
)


@dataclass
class SubTask:
    index: int
    task_name: str
    task_id: int
    clause: str
    canonical_instruction: str
    embedding: np.ndarray  # (512,) float32
    confidence: float
    scores: dict[str, float] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    timeout_s: float = 30.0
    visual_isaac_mission: str | None = None
    terrain_type: str = "flat"
    visual_target: str = "open_floor"
    direct_controller: str = ""
    parallel_overlay: str | None = None


@dataclass
class TaskPlan:
    raw_instruction: str
    subtasks: list[SubTask]
    is_compound: bool
    encoder_backend: str
    terrain_type: str = "flat"
    terrain_zh: str = "平坦地面"
    execution_mode: str = CASE_1_DIRECT_SKILL
    mode_zh: str = "模式 1：视觉确认后直接调用既有动作"
    mode_reason: str = ""
    visual_requirements: list[str] = field(default_factory=list)
    has_parallel_composition: bool = False

    def summary(self) -> dict[str, Any]:
        return {
            "raw_instruction": self.raw_instruction,
            "terrain_type": self.terrain_type,
            "terrain_zh": self.terrain_zh,
            "execution_mode": self.execution_mode,
            "mode_zh": self.mode_zh,
            "mode_reason": self.mode_reason,
            "visual_requirements": list(self.visual_requirements),
            "is_compound": self.is_compound,
            "has_parallel_composition": self.has_parallel_composition,
            "encoder_backend": self.encoder_backend,
            "subtasks": [
                {
                    "index": s.index,
                    "task_name": s.task_name,
                    "task_id": s.task_id,
                    "clause": s.clause,
                    "terrain_type": s.terrain_type,
                    "visual_target": s.visual_target,
                    "direct_controller": s.direct_controller,
                    "parallel_overlay": s.parallel_overlay,
                    "confidence": round(s.confidence, 4),
                    "params": s.params,
                    "timeout_s": s.timeout_s,
                    "visual_isaac_mission": s.visual_isaac_mission,
                }
                for s in self.subtasks
            ],
        }


# Alias for clearer semantic naming in the refactored stack
InstructionPlan = TaskPlan


class NaturalLanguageParser:
    """Clarifies Terrain + Intent/Goal + Visual Requirement + Case 1/2 Execution Mode."""

    def __init__(
        self,
        encoder: LanguageEncoder | None = None,
        tasks_yaml: str | Path = DEFAULT_TASKS_YAML,
    ) -> None:
        self.encoder = encoder if encoder is not None else LanguageEncoder()
        raw = yaml.safe_load(Path(tasks_yaml).read_text(encoding="utf-8"))
        self.terrains_cfg: dict[str, dict[str, Any]] = raw.get("terrains", {})
        self.tasks_cfg: dict[str, dict[str, Any]] = raw["tasks"]
        self._proto_embeddings: dict[str, np.ndarray] = {}
        for name, cfg in self.tasks_cfg.items():
            protos = [cfg["default_instruction"], cfg["zh_name"], cfg["en_name"], *cfg.get("prototypes", [])]
            self._proto_embeddings[name] = self.encoder.encode(protos)  # (P, D)

    @staticmethod
    def _split_clauses(instruction: str) -> list[str]:
        text = instruction.strip()
        if not text:
            return []
        # Keep parallel clauses ("边走边挥手", "run while waving") intact as ONE parallel composed task
        if PARALLEL_WAVE_REGEX.search(text) and not re.search(r"然后|接着|之后|随后|最后|then\b", text, re.IGNORECASE):
            return [text]
        # Preserve "上下楼" / "先上楼再下楼" / "爬上楼梯再走下来" as one stairs subtask when no other goals exist
        if re.search(r"上.*楼.*下(?:.*楼|来)|up.*down.*stairs", text, re.IGNORECASE) and not re.search(
            r"水杯|杯子|房|门|跳|障碍|柱|挥手|斜坡|复杂|cup|room|door|jump|wave|slope|complex|pillar|obstacle|avoid", text, re.IGNORECASE
        ):
            return [text]
        # Preserve single-clause complex terrain descriptions like "走上斜坡并越过起伏地面绕过柱子"
        if re.search(r"复杂地形|斜坡.*起伏|崎岖|complex\s+terrain|rough\s+terrain", text, re.IGNORECASE) and not re.search(
            r"然后|接着|最后|水杯|杯子|房间|挥手|cup|room|wave|then\b", text, re.IGNORECASE
        ):
            return [text]
        parts = [p.strip(" ，,。.;；") for p in CLAUSE_SPLIT_REGEX.split(text)]
        expanded: list[str] = []
        for p in parts:
            p = re.sub(r"^(?:请|请你|帮我|机器人|先|首先|first|please)\s*", "", p, flags=re.IGNORECASE).strip()
            # Split fused "进入房间拿起水杯" into ["进入房间", "拿起水杯"] so enter_room is never dropped!
            m_rc = re.match(
                r"^(.*?(?:进入房间|进房间|进屋里|进屋|走进屋子|走进房间|enter\s+(?:the\s+)?room))\s*(?:并|去|来|and)?\s*((?:拿起|端起|抓住|抓取|去拿|拿|取|pick\s*up|grab).*(?:水杯|杯子|cup).*)$",
                p,
                flags=re.IGNORECASE,
            )
            if m_rc:
                expanded.extend([m_rc.group(1).strip(), m_rc.group(2).strip()])
            else:
                expanded.append(p)
        parts = [p for p in expanded if len(p) >= 2]
        return parts if parts else [text]

    @staticmethod
    def _detect_explicit_terrain(text: str) -> str | None:
        for terrain_key in ("complex_rough", "stairs", "table_cup", "doorway_room", "low_obstacle", "pillars", "flat"):
            for pat in TERRAIN_CUE_PATTERNS.get(terrain_key, []):
                if re.search(pat, text, re.IGNORECASE):
                    return terrain_key
        return None

    @staticmethod
    def _extract_params(clause: str, task_name: str) -> dict[str, Any]:
        params: dict[str, Any] = {"speed_scale": 1.0}
        if re.search(r"快|跑|迅速|加速|fast|quick|run|sprint", clause, re.IGNORECASE):
            params["speed_scale"] = 1.25
        elif re.search(r"慢|小心|谨慎|轻轻|slow|careful", clause, re.IGNORECASE):
            params["speed_scale"] = 0.75

        m_dist = re.search(r"(\d+(?:\.\d+)?)\s*(?:米|m\b)", clause, re.IGNORECASE)
        if m_dist:
            params["distance_m"] = float(m_dist.group(1))
        elif re.search(r"两米", clause):
            params["distance_m"] = 2.0
        elif re.search(r"三米", clause):
            params["distance_m"] = 3.0

        m_deg = re.search(r"(\d+(?:\.\d+)?)\s*(?:度|deg|°)", clause, re.IGNORECASE)
        if m_deg:
            params["angle_deg"] = float(m_deg.group(1))
        elif re.search(r"一百八|掉头|回头", clause):
            params["angle_deg"] = 180.0
        elif re.search(r"一百二", clause):
            params["angle_deg"] = 120.0
        elif re.search(r"九十度|直角", clause):
            params["angle_deg"] = 90.0
        elif re.search(r"六十度", clause):
            params["angle_deg"] = 60.0
        elif re.search(r"四十五度", clause):
            params["angle_deg"] = 45.0
        elif re.search(r"三十度", clause):
            params["angle_deg"] = 30.0
        elif task_name == "turn_in_place":
            params["angle_deg"] = 45.0

        if re.search(r"向左|左转|左边|左手|left", clause, re.IGNORECASE):
            params["direction_hint"] = "left"
            params["arm_side"] = "left"
        elif re.search(r"向右|右转|右边|右手|right", clause, re.IGNORECASE):
            params["direction_hint"] = "right"
            params["arm_side"] = "right"
        else:
            params["arm_side"] = "right"

        if task_name == "stairs":
            if re.search(r"上下|up\s*(?:and|&)\s*down", clause, re.IGNORECASE):
                params["stairs_mode"] = "up_and_down"
            else:
                has_up = bool(re.search(r"上楼|爬上|向上|up|ascend", clause, re.IGNORECASE))
                has_down = bool(re.search(r"下楼|走下|向下|down|descend", clause, re.IGNORECASE))
                if has_up and not has_down:
                    params["stairs_mode"] = "up_only"
                elif has_down and not has_up:
                    params["stairs_mode"] = "down_only"
                else:
                    params["stairs_mode"] = "up_and_down"

        if task_name == "pick_cup":
            if re.search(r"蓝|blue", clause, re.IGNORECASE):
                params["object_color"] = "blue"
            else:
                params["object_color"] = "red"

        if task_name == "complex_terrain":
            features = []
            if re.search(r"斜坡|坡道|slope|ramp", clause, re.IGNORECASE):
                features.append("slope")
            if re.search(r"不平|起伏|凹凸|崎岖|rough|uneven|irregular", clause, re.IGNORECASE):
                features.append("rough")
            if re.search(r"障碍|obstacle", clause, re.IGNORECASE):
                features.append("obstacle")
            if re.search(r"柱|绕|pillar|bypass", clause, re.IGNORECASE):
                features.append("pillars")
            params["terrain_features"] = features or ["slope", "rough", "obstacle", "pillars"]

        return params

    def _score_clause(self, clause: str) -> tuple[str, float, dict[str, float], np.ndarray, str | None]:
        emb = self.encoder.encode(clause)  # (D,)
        parallel_overlay: str | None = None

        # Detect explicit parallel action composition (e.g., "边走边挥手", "边跑边挥手", "边转弯边挥手")
        if PARALLEL_WAVE_REGEX.search(clause):
            parallel_overlay = "wave"

        scores: dict[str, float] = {}
        for name, proto_mat in self._proto_embeddings.items():
            sims = proto_mat @ emb
            topk = np.sort(sims)[-min(2, len(sims)):]
            dense_score = float(0.65 * topk[-1] + 0.35 * topk.mean())
            cue_hits = sum(1 for pat in SKILL_CUE_PATTERNS.get(name, []) if re.search(pat, clause, re.IGNORECASE))
            cue_bonus = min(0.55, 0.28 * cue_hits)
            scores[name] = dense_score + cue_bonus

        # Precision domain disambiguation so overlapping words never misroute
        has_complex = bool(re.search(r"复杂地形|崎岖|斜坡|坡道|凹凸|起伏|不平|综合地形|complex\s+terrain|rough\s+terrain|slope|ramp|uneven", clause, re.IGNORECASE))
        has_obstacle_jump = bool(re.search(r"(?:跳|跃|跨).*?(?:障|栏|过)|hurdle|jump\s+over|leap\s+over|vault", clause, re.IGNORECASE))
        has_vertical_jump = bool(re.search(r"原地跳|屈膝跳|跳一下|起跳|向上跳|垂直跳|vertical\s+jump|jump\s+up|jump\s+in\s+place", clause, re.IGNORECASE))
        has_any_jump = bool(re.search(r"跳|跃|jump|leap", clause, re.IGNORECASE))
        has_cup = bool(re.search(r"水杯|杯子|cup|mug", clause, re.IGNORECASE))
        has_stairs = bool(re.search(r"楼梯|台阶|上楼|下楼|上下楼|stairs|staircase", clause, re.IGNORECASE))
        has_room = bool(re.search(r"房间|门口|进门|进屋|room|doorway", clause, re.IGNORECASE))
        has_wave = bool(re.search(r"挥手|挥挥手|打招呼|招手|致意|wave|greet", clause, re.IGNORECASE))
        has_run = bool(re.search(r"跑步|小跑|奔跑|快跑|\brun\b|\bjog\b", clause, re.IGNORECASE))
        has_turn = bool(re.search(r"左转|右转|转弯|转身|掉头|turn\s+(?:left|right|around)", clause, re.IGNORECASE))
        has_pillar = bool(re.search(r"避障|绕过|柱子|绕桩|绿色|终点|avoid|slalom|pillar", clause, re.IGNORECASE))
        has_walk = bool(re.search(r"往前走|向前走|直走|走几步|走.*米|walk\s+forward|move\s+forward", clause, re.IGNORECASE))

        if parallel_overlay == "wave":
            # Base locomotion skill owns lower-body; wave becomes parallel upper-body overlay!
            scores["wave_stand"] -= 0.40
            if has_run:
                scores["run_forward"] += 0.65
            elif has_turn:
                scores["turn_in_place"] += 0.65
            else:
                scores["walk_forward"] += 0.65

        if has_complex:
            scores["complex_terrain"] += 0.55
        if has_obstacle_jump:
            scores["jump_obstacle"] += 0.55
            scores["jump_vertical"] -= 0.15
        elif has_vertical_jump:
            scores["jump_vertical"] += 0.55
            scores["jump_obstacle"] -= 0.15
        elif has_any_jump:
            scores["jump_obstacle"] += 0.35
        if has_cup:
            scores["pick_cup"] += 0.50
        if has_stairs and not has_complex:
            scores["stairs"] += 0.45
        if has_room:
            scores["enter_room"] += 0.45
        if has_wave and parallel_overlay is None:
            scores["wave_stand"] += 0.45
        if has_run and parallel_overlay is None and not has_complex and not has_obstacle_jump:
            scores["run_forward"] += 0.40
        if has_turn and parallel_overlay is None and not has_room and not has_pillar:
            scores["turn_in_place"] += 0.40
        if has_pillar and not has_complex and not has_obstacle_jump:
            scores["avoid_obstacle"] += 0.35
        if has_walk and not (has_complex or has_room or has_pillar or has_cup or has_stairs or has_obstacle_jump):
            scores["walk_forward"] += 0.35

        best_name = max(scores, key=lambda k: scores[k])
        vals = np.array(list(scores.values()), dtype=np.float64)
        exp_v = np.exp((vals - vals.max()) * 6.0)
        probs = exp_v / exp_v.sum()
        best_idx = list(scores.keys()).index(best_name)
        confidence = float(probs[best_idx])
        return best_name, confidence, scores, emb, parallel_overlay

    def parse(self, instruction: str) -> TaskPlan:
        clauses = self._split_clauses(instruction)
        if not clauses:
            clauses = ["原地保持平衡并挥手打招呼"]

        # Global terrain hint (e.g., "在复杂地形上先绕柱再挥手")
        global_terrain_hint = self._detect_explicit_terrain(instruction)

        subtasks: list[SubTask] = []
        for idx, clause in enumerate(clauses):
            task_name, conf, scores, emb, parallel_overlay = self._score_clause(clause)
            cfg = self.tasks_cfg[task_name]
            canon_emb = self.encoder.encode(cfg["default_instruction"])
            blended = 0.65 * emb + 0.35 * canon_emb
            norm = float(np.linalg.norm(blended))
            if norm > 1e-8:
                blended = (blended / norm).astype(np.float32)

            clause_terrain = self._detect_explicit_terrain(clause) or str(cfg.get("default_terrain", "flat"))
            # If the specific clause is an action (like pick_cup/enter_room/jump_obstacle), keep its terrain
            if task_name in ("pick_cup", "stairs", "enter_room", "jump_obstacle", "avoid_obstacle", "complex_terrain"):
                clause_terrain = str(cfg.get("default_terrain", clause_terrain))

            subtasks.append(
                SubTask(
                    index=idx,
                    task_name=task_name,
                    task_id=int(cfg["id"]),
                    clause=clause,
                    canonical_instruction=cfg["default_instruction"],
                    embedding=blended,
                    confidence=conf,
                    scores={k: round(float(v), 4) for k, v in scores.items()},
                    params=self._extract_params(clause, task_name),
                    timeout_s=float(cfg.get("timeout_s", 30.0)),
                    visual_isaac_mission=cfg.get("visual_isaac_mission"),
                    terrain_type=clause_terrain,
                    visual_target=str(cfg.get("visual_target", "open_floor")),
                    direct_controller=str(cfg.get("direct_controller", "")),
                    parallel_overlay=parallel_overlay,
                )
            )

        # Merge consecutive stairs ("先上楼梯再下楼梯") into one up_and_down stairs task
        merged: list[SubTask] = []
        for st in subtasks:
            if merged and merged[-1].task_name == st.task_name and st.task_name == "stairs":
                merged[-1].clause = f"{merged[-1].clause} -> {st.clause}"
                merged[-1].params["stairs_mode"] = "up_and_down"
            else:
                st.index = len(merged)
                merged.append(st)

        is_compound = len(merged) > 1
        has_parallel = any(s.parallel_overlay is not None for s in merged)
        has_complex_terrain = (
            global_terrain_hint == "complex_rough"
            or any(s.terrain_type == "complex_rough" or s.task_name == "complex_terrain" for s in merged)
        )

        # Explicitly decide OVERALL terrain_type & Case (1) vs Case (2) execution mode!
        if has_complex_terrain:
            overall_terrain = "complex_rough"
            exec_mode = CASE_2_COMPLEX_COMPOSED
            mode_zh = "模式 2：复杂地形/复合目标 → Low_Level_balance 动作组合"
            mode_reason = (
                "指令明确涉及复杂/起伏地形（斜坡、不平地面、综合障碍），"
                "先明确地形与目标并在 Low_Level_balance（残差平衡+技能调度器+组合器）基础上执行动作组合"
            )
        elif is_compound or has_parallel:
            overall_terrain = "compound_arena" if is_compound else merged[0].terrain_type
            exec_mode = CASE_2_COMPLEX_COMPOSED
            mode_zh = "模式 2：复杂地形/复合目标 → Low_Level_balance 动作组合"
            if has_parallel:
                mode_reason = (
                    f"指令要求并行动作组合（{merged[0].task_name} + {merged[0].parallel_overlay}），"
                    "通过 Low_Level_balance compose_parallel 在下肢平衡基础上叠加动作"
                )
            else:
                seq_str = " → ".join(s.task_name for s in merged)
                mode_reason = (
                    f"指令包含多阶段复合目标（{seq_str}），"
                    "先明确各段地形与目标，再基于 Low_Level_balance SkillScheduler 进行平滑动作组合"
                )
        else:
            overall_terrain = merged[0].terrain_type
            exec_mode = CASE_1_DIRECT_SKILL
            mode_zh = "模式 1：视觉确认后直接调用既有动作"
            mode_reason = (
                f"明确地形为「{self.terrains_cfg.get(overall_terrain, {}).get('zh_name', overall_terrain)}」、"
                f"单一标准意图「{merged[0].task_name}」，经第一视角视觉确认后直接调用 "
                f"{merged[0].direct_controller}"
            )

        terrain_zh = str(self.terrains_cfg.get(overall_terrain, {}).get("zh_name", overall_terrain))
        visual_reqs = [s.visual_target for s in merged]

        return TaskPlan(
            raw_instruction=instruction,
            subtasks=merged,
            is_compound=is_compound,
            encoder_backend=self.encoder.backend,
            terrain_type=overall_terrain,
            terrain_zh=terrain_zh,
            execution_mode=exec_mode,
            mode_zh=mode_zh,
            mode_reason=mode_reason,
            visual_requirements=visual_reqs,
            has_parallel_composition=has_parallel,
        )
