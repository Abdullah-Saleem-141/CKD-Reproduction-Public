"""Published D1 order, raw input vocabulary and presentation groups."""
from dataclasses import dataclass

from ml_ckdp.feature_selection import PUBLISHED
from ml_ckdp.preprocessing import CATEGORIES, LEVELS

ORDER = tuple(PUBLISHED[1])
RAW = tuple(name.removesuffix("_le") for name in ORDER)
INFO = {"name": ("Case name", ()), "sex": ("Sex", ("Female", "Male")),
        "bg": ("Blood group", ("A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"))}


@dataclass(frozen=True)
class Field:
    name: str
    label: str
    unit: str = ""

    @property
    def choices(self):
        if self.name == "sg":
            return tuple(f"{v:.3f}" for v in LEVELS["sg"])
        if self.name in LEVELS:
            return tuple(map(str, LEVELS[self.name]))
        return CATEGORIES.get(self.name, ())


GROUPS = (
    ("Blood measurements", "pulse", (
        Field("age", "Age", "years"), Field("bp", "Blood pressure", "mmHg"),
        Field("bgr", "Random glucose", "mg/dL"), Field("bu", "Blood urea", "mg/dL"),
        Field("sc", "Serum creatinine", "mg/dL"), Field("hemo", "Hemoglobin", "g"),
        Field("sod", "Sodium", "mEq/L"), Field("pot", "Potassium", "mEq/L"),
        Field("wc", "White cell count", "cells/mm³"))),
    ("Urinalysis", "drop", (
        Field("sg", "Specific gravity"), Field("al", "Albumin"), Field("su", "Sugar"),
        Field("rbc", "Red blood cells"), Field("pc", "Pus cells"),
        Field("pcc", "Pus cell clumps"), Field("ba", "Bacteria"))),
    ("Medical history", "clipboard", (
        Field("htn", "Hypertension"), Field("dm", "Diabetes mellitus"),
        Field("cad", "Coronary artery disease"), Field("appet", "Appetite"),
        Field("pe", "Pedal edema"), Field("ane", "Anemia"))),
)
FIELDS = {f.name: f for _, _, fields in GROUPS for f in fields}
if set(FIELDS) != set(RAW) or sum(len(g[2]) for g in GROUPS) != len(ORDER):
    raise ValueError("Form fields must cover D1 exactly once")


def display(value):
    return "Not present" if value == "notpresent" else str(value).capitalize()


# Invented teaching examples, unrelated to individual rows.
EXAMPLES = {
    "A": dict(zip(RAW, ("35", "80", "1.020", "0", "0", "100", "28", "0.9", "140", "4.2",
                       "15", "7200", "normal", "normal", "notpresent", "notpresent", "no",
                       "no", "no", "good", "no", "no"), strict=True)),
    "B": dict(zip(RAW, ("62", "100", "1.010", "3", "2", "240", "95", "4.2", "132", "5.1",
                       "9", "11200", "abnormal", "abnormal", "present", "present", "yes",
                       "yes", "no", "poor", "yes", "yes"), strict=True)),
}
