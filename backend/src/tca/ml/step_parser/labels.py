"""Token label scheme for the learned step parser.

Steps are tagged token by token (BIO). Action steps and expected results share one model;
an input prefix tells them apart.

Action steps
  ACT_<TYPE>  the verb (or "and" for an inherited verb) - marks where an action starts
  TARGET      the element the action is about ("the Login button")
  VALUE       what to type or choose
  DATA        "valid data" / "valid" - fill from the project's test data
  CONTEXT     disambiguates repeated elements ("for Coffee Mug")
  URL         a literal address

Expected results
  TEXT        text that should be visible
  ETARGET     element whose value is checked ("Cart counter")
  EVALUE      the value it should show
  PAGE        a page or form that should be displayed
  FIRST       the item that should come first in a list
"""

ACTION_PREFIX = "action: "
EXPECTED_PREFIX = "expected: "

ACTION_TYPES = ["click", "fill", "select", "check", "uncheck", "navigate", "reload", "observe"]
ENTITIES = (
    [f"ACT_{t.upper()}" for t in ACTION_TYPES]
    + ["TARGET", "VALUE", "DATA", "CONTEXT", "URL"]
    + ["TEXT", "ETARGET", "EVALUE", "PAGE", "FIRST"]
)
LABELS = ["O"] + [f"{p}-{e}" for e in ENTITIES for p in ("B", "I")]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = dict(enumerate(LABELS))
