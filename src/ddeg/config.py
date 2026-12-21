"""Study configuration: indicator blocks, CIPP mapping and fixed analysis settings.

Indicators are identified by their 1-based position in the 198-column analysis
matrix (``I001`` ... ``I198``). The order follows the online questionnaire and is
documented in ``data/codebook.csv``.
"""
from __future__ import annotations

from dataclasses import dataclass

RANDOM_STATE = 42
N_INIT = 10
STAGE1_K_GRID = (2, 3, 4, 5)
STAGE2_K_GRID = (2, 3, 4, 5, 6)
STAGE2_K = 3
N_INDICATORS = 198


@dataclass(frozen=True)
class Group:
    gid: int          # 1..31
    first: int        # first indicator (1-based, inclusive)
    last: int         # last indicator (1-based, inclusive)
    name: str
    cipp: str

    @property
    def code(self) -> str:
        return f"G{self.gid:02d}"

    @property
    def columns(self) -> list[str]:
        return [indicator_name(i) for i in range(self.first, self.last + 1)]


def indicator_name(i: int) -> str:
    return f"I{i:03d}"


INDICATORS = [indicator_name(i) for i in range(1, N_INDICATORS + 1)]

GROUPS: list[Group] = [
    Group(1, 1, 4, "School characteristics", "Context"),
    Group(2, 5, 5, "Students per class", "Context"),
    Group(3, 6, 6, "Satellite campuses", "Context"),
    Group(4, 7, 7, "Multigrade classes", "Context"),
    Group(5, 8, 8, "Ethnic-minority students (reverse-coded share)", "Context"),
    Group(6, 9, 9, "Poor/near-poor students (reverse-coded share)", "Context"),
    Group(7, 10, 10, "Participation in extracurricular activities", "Product"),
    Group(8, 11, 11, "Promotion rate", "Product"),
    Group(9, 12, 18, "Student learning outcomes", "Product"),
    Group(10, 19, 23, "Managers' qualifications", "Input"),
    Group(11, 24, 25, "Managers by employment mode", "Input"),
    Group(12, 26, 28, "Managers meeting principal standards", "Input"),
    Group(13, 29, 30, "Core-cadre managers", "Input"),
    Group(14, 31, 31, "Teacher-to-class ratio", "Input"),
    Group(15, 32, 35, "Teacher/staff seniority", "Input"),
    Group(16, 36, 38, "Teachers by employment mode", "Input"),
    Group(17, 39, 43, "Teachers' training level", "Input"),
    Group(18, 44, 49, "Teachers' field of training", "Input"),
    Group(19, 50, 52, "Teachers meeting training standards", "Input"),
    Group(20, 53, 55, "Teachers meeting professional standards", "Input"),
    Group(21, 56, 58, "Teachers meeting title standards", "Input"),
    Group(22, 59, 60, "Core-cadre teachers", "Input"),
    Group(23, 61, 63, "Teacher achievements", "Input/Product"),
    Group(24, 64, 89, "Teacher sufficiency by subject", "Input"),
    Group(25, 90, 134, "Facility and infrastructure sufficiency", "Input"),
    Group(26, 135, 170, "Equipment sufficiency", "Input"),
    Group(27, 171, 177, "School education-plan development", "Process"),
    Group(28, 178, 178, "Subject-plan development", "Process"),
    Group(29, 179, 183, "Education-plan implementation", "Process"),
    Group(30, 184, 191, "Teacher professional development", "Process"),
    Group(31, 192, 198, "Supervision and plan adjustment", "Process"),
]

GROUP_CODES = [g.code for g in GROUPS]

# Stage 1: k is the silhouette maximiser over STAGE1_K_GRID (ties -> smaller k),
# except where two solutions were practically indistinguishable and the
# three-cluster solution was retained because it separates an intermediate tier.
STAGE1_K_OVERRIDES = {"G24": 3, "G26": 3}

# Groups used to orient the archetypes (see ddeg.archetypes).
CONTEXT_GROUP = "G05"
RESOURCE_GROUPS = ("G24", "G25", "G26")
OUTCOME_GROUP = "G09"
