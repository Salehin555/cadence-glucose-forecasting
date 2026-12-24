import matplotlib as mpl, matplotlib.pyplot as plt
INK, GRID = "#000000", "#DADDE3"   # all lettering is black
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"
# one colour per method, the same in every figure
COL = dict(persistence=BLUE, nbeats=ORANGE, fixed_blend=AQUA, gate_source_only=YELLOW, gate_target_unseen=MAGENTA, online_router=GREEN, gate_target_informed=VIOLET)
# populations have colours of their own, so that no colour means both a population and a method
POP = {"Pregnancy": "#b3245f", "Type 2": "#2aa198", "Type 1": "#3d5a98", "Type 1, children": "#c9851a"}
COHORT = {"GLAM": "Pregnancy", "Shanghai": "Type 2", "DCLP5": "Type 1, children", "Replace-BG": "Type 1", "FLAIR": "Type 1", "DCLP3": "Type 1", "IOBP2": "Type 1"}
mpl.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK, "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "pdf.fonttype": 42, "xtick.labelsize": 9, "ytick.labelsize": 9})
SEQ = mpl.colors.LinearSegmentedColormap.from_list("s", ["#FFFFFF", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
DIV = mpl.colors.LinearSegmentedColormap.from_list("d", ["#3f93ee", "#a9d0f9", "#f7f7f7", "#fbc3a4", "#f4743b"])   # light enough for black numbers
W = 129 / 25.4   # journal width for a single-column page, inches


def tag(ax, letters="abc", x=0, y=1.02):
    """Panel letters only: the journal does not allow titles inside a figure."""
    for a, l in zip(ax, letters): a.text(x, y, l, transform=a.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left", color=INK)
