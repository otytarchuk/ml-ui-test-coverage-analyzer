from tca.executor.config import ProjectConfig
from tca.executor.parsing import VALID_DATA, Action, ActionType, AssertionType
from tca.executor.runner import expand_test_data
from tca.ml.step_parser.decode import SpanDecoder
from tca.ml.step_parser.evaluate import action_key
from tca.ml.step_parser.labels import LABELS
from tca.ml.step_parser.synth import generate

decoder = SpanDecoder({"cart": "#/cart"})


def spans(text: str, *parts: tuple[str, str]) -> list[tuple[int, int, str]]:
    """Locate each (substring, entity) in order."""
    out, pos = [], 0
    for sub, ent in parts:
        i = text.index(sub, pos)
        out.append((i, i + len(sub), ent))
        pos = i + len(sub)
    return out


def keys(actions):
    return [action_key(a.model_dump(mode="json")) for a in actions]


def test_list_of_fields_with_test_data_and_one_value():
    t = "Fill in valid name, address, city and ZIP 12345"
    got = decoder.actions(
        t,
        spans(
            t,
            ("Fill in", "ACT_FILL"),
            ("valid", "DATA"),
            ("name", "TARGET"),
            ("address", "TARGET"),
            ("city", "TARGET"),
            ("ZIP", "TARGET"),
            ("12345", "VALUE"),
        ),
    )
    assert [(a.target, a.value) for a in got] == [
        ("name", VALID_DATA),
        ("address", VALID_DATA),
        ("city", VALID_DATA),
        ("ZIP", "12345"),
    ]


def test_value_pairs_with_nearest_target():
    t = "Fill all address fields, using 12AB as ZIP code"
    got = decoder.actions(
        t,
        spans(
            t,
            ("Fill all", "ACT_FILL"),
            ("address fields", "TARGET"),
            ("12AB", "VALUE"),
            ("ZIP code", "TARGET"),
        ),
    )
    assert [(a.target, a.value) for a in got] == [
        ("address fields", VALID_DATA),
        ("ZIP code", "12AB"),
    ]


def test_inherited_verb_and_verb_as_label_and_unknown_lead():
    t = "Type 'a' in username and 'b' in password"
    got = decoder.actions(
        t,
        spans(
            t,
            ("Type", "ACT_FILL"),
            ("a", "VALUE"),
            ("username", "TARGET"),
            ("and", "ACT_FILL"),
            ("b", "VALUE"),
            ("password", "TARGET"),
        ),
    )
    assert [(a.target, a.value) for a in got] == [("username", "a"), ("password", "b")]

    t = "Save the profile"
    assert (
        decoder.actions(t, spans(t, ("Save", "ACT_CLICK"), ("profile", "TARGET")))[0].target
        == "Save profile"
    )

    t = "Scroll down and click Load more"
    got = decoder.actions(t, spans(t, ("click", "ACT_CLICK"), ("Load more", "TARGET")))
    assert [a.type for a in got] == [ActionType.UNSUPPORTED, ActionType.CLICK]


def test_navigate_to_known_page_and_unknown_page():
    t = "Go to the cart page"
    assert (
        decoder.actions(t, spans(t, ("Go to", "ACT_NAVIGATE"), ("cart", "TARGET")))[0].url
        == "#/cart"
    )
    t = "Open Settings"
    assert (
        decoder.actions(t, spans(t, ("Open", "ACT_NAVIGATE"), ("Settings", "TARGET")))[0].type
        is ActionType.CLICK
    )


def test_expected_results():
    t = "Error 'Bad input' is shown"
    (a,) = decoder.assertions(t, spans(t, ("Bad input", "TEXT")))
    assert (a.type, a.text, a.exact) == (AssertionType.TEXT_VISIBLE, "Bad input", True)
    t = "Cart counter shows 3"
    (a,) = decoder.assertions(t, spans(t, ("Cart counter", "ETARGET"), ("3", "EVALUE")))
    assert (a.target, a.value) == ("Cart counter", "3")
    t = "Silk Scarf appears first"
    assert (
        decoder.assertions(t, spans(t, ("Silk Scarf", "FIRST")))[0].type
        is AssertionType.ORDER_FIRST
    )
    assert decoder.assertions("Nothing happens", [])[0].type is AssertionType.UNSUPPORTED


def test_expand_test_data():
    cfg = ProjectConfig(
        test_data={
            "Full name": "Alex",
            "Street address": "1 Main St",
            "City": "Cork",
            "ZIP code": "12345",
        },
        field_groups={"address": ["Full name", "Street address", "City", "ZIP code"]},
    )
    group = expand_test_data(
        [Action(type=ActionType.FILL, target="address fields", value=VALID_DATA)], cfg
    )
    assert [(a.target, a.value) for a in group] == [
        ("Full name", "Alex"),
        ("Street address", "1 Main St"),
        ("City", "Cork"),
        ("ZIP code", "12345"),
    ]
    single = expand_test_data(
        [Action(type=ActionType.FILL, target="address", value=VALID_DATA)], cfg
    )
    assert [(a.target, a.value) for a in single] == [("Street address", "1 Main St")]
    unknown = expand_test_data(
        [Action(type=ActionType.FILL, target="passport", value=VALID_DATA)], cfg
    )
    assert unknown[0].type is ActionType.UNSUPPORTED
    plain = Action(type=ActionType.FILL, target="City", value="Paris")
    assert expand_test_data([plain], cfg) == [plain]


def test_synthetic_data_is_deterministic_and_well_formed():
    a, b = generate(300, seed=5), generate(300, seed=5)
    assert [e.text for e in a] == [e.text for e in b]
    entities = {lab.split("-", 1)[1] for lab in LABELS if lab != "O"}
    for e in a:
        for s, t, lab in e.spans:
            assert lab in entities and 0 <= s < t <= len(e.text)
    demo_products = {
        "Coffee Mug",
        "Travel Backpack",
        "Wireless Mouse",
        "Notebook A5",
        "USB-C Cable",
        "Water Bottle",
    }
    assert not any(p in e.text for e in generate(3000, seed=1) for p in demo_products)
