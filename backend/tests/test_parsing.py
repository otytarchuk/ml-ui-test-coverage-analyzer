import pytest

from tca.executor.parsing import ActionType as A
from tca.executor.parsing import AssertionType as S
from tca.executor.parsing import RuleStepParser

PAGES = {"cart": "#/cart", "checkout": "#/checkout", "my account": "#/account"}
parser = RuleStepParser(PAGES)


def acts(text: str) -> list[tuple[str, str, str]]:
    return [(a.type.value, a.url or a.target, a.value) for a in parser.parse(text).actions]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Open the login page http://localhost:8711", [("navigate", "http://localhost:8711", "")]),
        ("Enter 'standard_user' in the Username field", [("fill", "Username", "standard_user")]),
        ("Type demo_pass123 into the password input", [("fill", "password", "demo_pass123")]),
        ("Fill in username with standard_user", [("fill", "username", "standard_user")]),
        ("Enter '1 Main Street' as street address", [("fill", "street address", "1 Main Street")]),
        ("Set Quantity for Coffee Mug to 3", [("fill", "Quantity for Coffee Mug", "3")]),
        ("Search for 'xyz123'", [("fill", "search", "xyz123")]),
        ("Press Log in", [("click", "Log in", "")]),
        ("Click 'Log in' without entering anything", [("click", "Log in", "")]),
        ("Click 'Log out' in the top bar", [("click", "Log out", "")]),
        ("Save the profile", [("click", "Save profile", "")]),
        (
            "Select 'Electronics' from the Category dropdown",
            [("select", "Category", "Electronics")],
        ),
        ("Tick the terms and conditions checkbox", [("check", "terms and conditions", "")]),
        ("Reload the page", [("reload", "", "")]),
        ("Go to the cart page", [("navigate", "#/cart", "")]),
        ("Proceed to checkout from the cart", [("navigate", "#/checkout", "")]),
        ("Look at the cart counter", [("observe", "", "")]),
        (
            "Type 'ghost' in the username box and 'whatever' in the password box",
            [("fill", "username", "ghost"), ("fill", "password", "whatever")],
        ),
        (
            "Clear Display name and type 'Alex D.'",
            [("fill", "Display name", ""), ("fill", "Display name", "Alex D.")],
        ),
        (
            "Check the terms box and click Place order",
            [("check", "terms", ""), ("click", "Place order", "")],
        ),
        ("Complete the address fields with valid data", [("unsupported", "", "")]),
        ("Do a barrel roll", [("unsupported", "", "")]),
    ],
)
def test_actions(text, expected):
    assert acts(text) == expected


def test_context_for_repeated_buttons():
    (action,) = parser.parse("Add Wireless Mouse to the cart again").actions
    assert (action.type, action.target, action.context) == (
        A.CLICK,
        "Add to cart",
        "Wireless Mouse",
    )


@pytest.mark.parametrize(
    ("expected", "kind", "text", "target", "value"),
    [
        ("Error 'Invalid username or password' is displayed", S.TEXT_VISIBLE, "Invalid username or password", "", ""),
        ("Products page is shown", S.PAGE, "Products", "", ""),
        ("User is redirected back to the sign in page", S.PAGE, "sign in", "", ""),
        ("Cart counter shows 1", S.ELEMENT_TEXT, "", "Cart counter", "1"),
        ("Phone number field still contains +353 1 234 5678", S.ELEMENT_TEXT, "", "Phone number", "+353 1 234 5678"),
        ("Only Coffee Mug is listed", S.TEXT_VISIBLE, "Coffee Mug", "", ""),
        ("Profile updated message appears", S.TEXT_VISIBLE, "Profile updated", "", ""),
        ("Notebook A5 is the first product", S.UNSUPPORTED, "", "", ""),
    ],
)  # fmt: skip
def test_assertions(expected, kind, text, target, value):
    first = parser.parse("Look at it", expected).assertions[0]
    assert (first.type, first.text, first.target, first.value) == (kind, text, target, value)


def test_two_items_in_one_expected_result():
    got = parser.parse("x", "Only Wireless Mouse and USB-C Cable are shown").assertions
    assert [a.text for a in got] == ["Wireless Mouse", "USB-C Cable"]
