"""Synthetic training data for the step parser.

Generates manual-test-style steps and expected results with character-level labels from
templates, synonym lists and generic UI vocabulary. The demo shop's product names are
deliberately excluded so the demo test cases stay a fair evaluation set.
"""

import json
import random
import string
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Example:
    kind: str  # "action" | "expected"
    text: str = ""
    spans: list[tuple[int, int, str]] = field(default_factory=list)

    def add(self, piece: str, label: str | None = None) -> "Example":
        if label and piece:
            self.spans.append((len(self.text), len(self.text) + len(piece), label))
        self.text += piece
        return self

    def to_json(self) -> dict:
        return {"kind": self.kind, "text": self.text, "spans": self.spans}


# ----------------------------------------------------------------------------- vocabulary

BUTTONS = [
    "Log in", "Sign in", "Submit", "Save", "Save changes", "Cancel", "Delete", "Remove",
    "Add to cart", "Checkout", "Proceed to checkout", "Continue", "Next", "Back", "Search",
    "Apply", "Upload", "Download", "Edit profile", "Settings", "Log out", "Sign out", "Sign up",
    "Register", "Create account", "Forgot password", "Reset password", "Send", "Confirm", "OK",
    "Close", "Menu", "Help", "Contact us", "Subscribe", "Buy now", "Place order", "Update",
    "Refresh", "Filter", "Export", "Import", "New project", "Invite user", "Accept", "Decline",
    "Start", "Stop", "Pause", "Resume", "Shopping cart", "Notifications", "My account", "Profile",
    "Dashboard", "Home", "Orders", "Wishlist", "Add item", "Edit", "View details", "Show more",
    "Load more", "Clear filters", "Retry", "Get started", "Learn more", "Pay now", "Track order",
    "Continue shopping", "Go back", "Add address", "Change password", "Verify", "Done", "Finish",
]  # fmt: skip
ICON_TARGETS = [
    "cart icon",
    "bell icon",
    "search icon",
    "user avatar",
    "hamburger menu",
    "logo",
    "close icon",
    "settings gear",
]
FIELDS = [
    "Username", "Password", "Email", "Email address", "First name", "Last name", "Full name",
    "Phone number", "Phone", "Address", "Street address", "City", "ZIP code", "Postal code",
    "Company", "Card number", "Expiry date", "CVV", "Coupon code", "Promo code", "Search",
    "Message", "Comment", "Title", "Description", "Quantity", "Amount", "Date of birth",
    "Display name", "Website", "Job title", "Confirm password", "New password", "Current password",
    "Nickname", "Notes", "Discount code", "Gift card number", "House number", "Apartment",
    "Search orders", "Search items", "Search users", "Filter results", "Find a store", "Search help",
]  # fmt: skip
FIELD_SUFFIX = ["", " field", " input", " box", " text box", " textbox"]
SELECTS = {
    "Country": ["Ireland", "Germany", "France", "Spain", "Canada", "Japan"],
    "Category": ["Books", "Toys", "Garden", "Sports", "Music", "Home"],
    "Sort by": ["Newest", "Oldest", "Price (low to high)", "Price (high to low)", "Name (A to Z)", "Rating"],
    "Language": ["English", "German", "French", "Polish", "Ukrainian"],
    "Currency": ["EUR", "USD", "GBP", "PLN"],
    "Shipping method": ["Standard", "Express", "Next day", "Pickup"],
    "Size": ["S", "M", "L", "XL"],
    "Color": ["Red", "Blue", "Green", "Black"],
    "Time zone": ["UTC", "Europe/Dublin", "Europe/Kyiv"],
    "Role": ["Admin", "Editor", "Viewer"],
    "Status": ["Open", "Closed", "In progress"],
    "Priority": ["High", "Medium", "Low"],
    "Payment method": ["Credit card", "PayPal", "Invoice", "Bank transfer"],
}  # fmt: skip
SELECT_SUFFIX = ["", " dropdown", " list", " drop-down", " filter", " menu", " selector"]
CHECKBOXES = [
    "terms and conditions", "Remember me", "newsletter", "privacy policy", "Keep me signed in",
    "Send me updates", "I agree to the terms", "terms", "marketing emails", "Same as billing address",
    "Gift wrap", "Save card for later",
]  # fmt: skip
CHECK_SUFFIX = ["", " checkbox", " box", " option", " check box"]
PRODUCTS = [
    "Desk Lamp", "Yoga Mat", "Running Shoes", "Leather Wallet", "Tea Kettle", "Phone Case",
    "Sunglasses", "Bluetooth Speaker", "Graphic T-Shirt", "Ceramic Plate", "Office Chair",
    "Hiking Boots", "Rain Jacket", "Paper Towels", "Gaming Keyboard", "Plant Pot", "Wall Clock",
    "Baseball Cap", "Coffee Grinder", "Laptop Stand", "Pencil Case", "Scented Candle", "Cutting Board",
    "Pixel 8", "Monitor M27", "Kettle K2", "Router AX3000", "Planner A4", "Speaker S1", "Lamp L3",
]  # fmt: skip
RADIOS = [
    ("Invoice", "payment"), ("Credit card", "payment"), ("PayPal", "payment"), ("Express", "shipping"),
    ("Standard", "shipping"), ("Pickup", "delivery"), ("Monthly", "billing"), ("Yearly", "plan"), ("Dark", "theme"),
]  # fmt: skip
GROUPS = [
    "address",
    "shipping",
    "billing",
    "payment",
    "contact",
    "personal details",
    "registration",
    "profile",
]
PAGES = [
    "login",
    "home",
    "cart",
    "checkout",
    "settings",
    "profile",
    "dashboard",
    "orders",
    "search results",
    "account",
    "registration",
    "product",
    "sign up",
    "payment",
]
MESSAGES = [
    "Invalid email address", "Password is required", "Order placed successfully", "Item added to cart",
    "Your session has expired", "Settings saved", "Please accept the terms", "Payment failed",
    "Welcome back", "Account created", "No results found", "File uploaded", "Changes saved",
    "This field is required", "Coupon applied", "Something went wrong", "Email already in use",
    "Passwords do not match", "Thank you for your purchase!", "Profile updated", "Access denied",
    "Card number is invalid", "Your cart is empty", "Message sent", "Invalid credentials",
    "Name and email are required", "Password must be 8 characters", "Code must be 6 digits",
    "Card and CVV are invalid", "Start date must be before end date", "Login or password is wrong",
    "You must log in first", "Email and phone do not match", "Amount must be at least 10",
    "Title and description are required", "Only 3 items allowed", "PIN must be 4 digits",
]  # fmt: skip
ELEMENTS = [
    "Cart counter",
    "Total",
    "Subtotal",
    "Order total",
    "Badge",
    "Item count",
    "Balance",
    "Quantity",
    "Price",
    "Counter",
    "Unread count",
    "Tax",
    "Shipping cost",
    "Phone number",
    "Points",
]
VERB_CLICK = ["Click", "Click on", "Press", "Hit", "Tap", "Tap on", "Push", "Select", "Choose"]
VERB_CLICK_3P = ["User clicks", "The user clicks", "User presses", "User taps"]
VERB_FILL_IN = ["Enter", "Type", "Input", "Put", "Write", "Key in", "Provide"]
VERB_FILL_WITH = ["Fill in", "Fill", "Fill out", "Populate", "Complete"]
VERB_SET = ["Set", "Change", "Update", "Replace"]
VERB_SELECT = ["Select", "Choose", "Pick"]
VERB_CHECK = ["Tick", "Check", "Mark", "Enable", "Accept", "Agree to"]
VERB_UNCHECK = ["Untick", "Uncheck", "Disable"]
VERB_NAV = ["Open", "Go to", "Navigate to", "Visit", "Load", "Browse to"]
VERB_OBSERVE = ["Look at", "Check", "Verify", "Observe", "Wait for", "Note", "Inspect", "Find"]
VERB_AS_TARGET = ["Save", "Submit", "Apply", "Confirm", "Place", "Send", "Delete", "Remove", "Add"]
SHOWN = ["is displayed", "is shown", "appears", "is visible", "shows up", "is present", "pops up"]
SHOWN_PL = ["are displayed", "are shown", "appear", "are visible", "are listed"]
PREFIX_POLITE = ["", "", "", "", "Please ", "Now ", "Then "]


def _rand_value(rng: random.Random) -> str:
    kind = rng.randrange(8)
    if kind == 0:
        return rng.choice(["john_doe", "test_user", "admin", "qa.tester", "jane99", "user01"])
    if kind == 1:
        return "".join(rng.choices(string.ascii_letters + string.digits, k=rng.randint(6, 12)))
    if kind == 2:
        return f"{rng.choice(['anna', 'mark', 'test', 'qa'])}{rng.randint(1, 99)}@{rng.choice(['mail.com', 'example.org', 'test.io'])}"
    if kind == 3:
        return str(rng.randint(1, 99999))
    if kind == 4:
        return rng.choice(
            [
                "Dublin",
                "Berlin",
                "Kyiv",
                "Paris",
                "Main Street 5",
                "John Smith",
                "Maria Garcia",
                "Acme Ltd",
            ]
        )
    if kind == 5:
        return f"+{rng.randint(1, 99)} {rng.randint(10, 99)} {rng.randint(100, 999)} {rng.randint(1000, 9999)}"
    if kind == 6:
        return rng.choice(
            [
                "SPRING20",
                "WELCOME",
                "FREESHIP",
                "BLACK50",
                "VIP2024",
                "INVALID99",
                "TESTCODE",
                "wrong_password",
                "bad_pass1",
                "my_user_2",
                "NOPE",
            ]
        )
    return rng.choice(["hello world", "Lorem ipsum", "Great product", "12/2027", "2026-05-01"])


def _q(rng: random.Random, value: str, p: float = 0.45) -> tuple[str, str, str]:
    """Optionally quote a value; returns (open, value, close)."""
    if rng.random() < p:
        mark = rng.choice(["'", '"'])
        return mark, value, mark
    return "", value, ""


def _the(rng: random.Random, p: float = 0.5) -> str:
    return "the " if rng.random() < p else ""


def _url(rng: random.Random) -> str:
    host = rng.choice(
        [
            "http://localhost:3000",
            "https://staging.example.com",
            "http://127.0.0.1:8080",
            "https://app.test",
            "https://shop.example.org",
        ]
    )
    path = rng.choice(["", "/", "/login", "/#/cart", "/settings", "/products?id=7", "/#/account"])
    return host + path


# ----------------------------------------------------------------------------- actions


def _click(rng: random.Random, e: Example, verb: str | None = None) -> None:
    style = rng.randrange(10)
    if style <= 4:
        e.add(verb or rng.choice(VERB_CLICK + VERB_CLICK_3P), "ACT_CLICK").add(" ")
        target = rng.choice(BUTTONS if rng.random() < 0.85 else ICON_TARGETS)
        o, t, c = _q(rng, target, 0.3)
        e.add(_the(rng, 0.4) + o).add(t, "TARGET").add(c)
        e.add(rng.choice(["", "", " button", " link", " icon", " tab"]))
        if rng.random() < 0.15:
            e.add(
                rng.choice(
                    [
                        " in the top bar",
                        " in the header",
                        " at the bottom of the page",
                        " in the menu",
                    ]
                )
            )
        if rng.random() < 0.08:
            e.add(rng.choice([" without entering anything", " with all fields empty", " again"]))
    elif style <= 6:  # repeated element disambiguated by context
        e.add(verb or rng.choice(VERB_CLICK), "ACT_CLICK").add(" ")
        o, t, c = _q(
            rng,
            rng.choice(
                ["Add to cart", "Remove", "Edit", "Delete", "View", "Buy now", "Add to wishlist"]
            ),
            0.35,
        )
        e.add(_the(rng, 0.3) + o).add(t, "TARGET").add(c).add(rng.choice(["", " button"]))
        e.add(rng.choice([" for ", " next to ", " on ", " of "])).add(_the(rng, 0.2)).add(
            rng.choice(PRODUCTS), "CONTEXT"
        )
        e.add(rng.choice(["", "", " row", " card", " item"]))
    elif style == 7 and rng.random() < 0.4:  # radio option
        opt, group = rng.choice(RADIOS)
        e.add(verb or rng.choice(["Choose", "Select", "Pick", "Click"]), "ACT_CLICK").add(" ").add(
            _the(rng, 0.7)
        )
        e.add(f"{opt} {group}" if rng.random() < 0.7 else opt, "TARGET")
        e.add(rng.choice([" option", " radio button", " option", ""]))
    elif style == 7:  # "Add X to the cart"
        e.add(verb or "Add", "ACT_CLICK").add(" ").add(rng.choice(PRODUCTS), "CONTEXT").add(" ")
        e.add(rng.choice(["to the cart", "to cart", "to the basket", "to the wishlist"]), "TARGET")
        e.add(rng.choice(["", "", " again"]))
    else:  # verb is part of the label: "Save the profile", "Place the order"
        v = verb or rng.choice(VERB_AS_TARGET)
        e.add(v, "ACT_CLICK").add(" ").add(_the(rng, 0.7))
        e.add(
            rng.choice(
                [
                    "profile",
                    "order",
                    "form",
                    "changes",
                    "settings",
                    "comment",
                    "message",
                    "item",
                    "address",
                    "coupon",
                    "file",
                ]
            ),
            "TARGET",
        )


def _fill(rng: random.Random, e: Example, verb: str | None = None) -> None:
    field_name = rng.choice(FIELDS)
    suffix = rng.choice(FIELD_SUFFIX)
    value = _rand_value(rng)
    style = rng.randrange(9)
    if style <= 3:  # Enter V in/into the T field
        e.add(verb or rng.choice(VERB_FILL_IN), "ACT_FILL").add(" ")
        o, v, c = _q(rng, value)
        e.add(o).add(v, "VALUE").add(c).add(rng.choice([" in ", " into ", " in ", " as ", " for "]))
        e.add(_the(rng)).add(field_name, "TARGET").add(suffix)
    elif style <= 5:  # Fill in T with V / Set T to V
        if rng.random() < 0.6:
            e.add(verb or rng.choice(VERB_FILL_WITH), "ACT_FILL").add(" ").add(_the(rng)).add(
                field_name, "TARGET"
            ).add(suffix).add(" with ")
        else:
            e.add(verb or rng.choice(VERB_SET), "ACT_FILL").add(" ").add(_the(rng)).add(
                field_name, "TARGET"
            ).add(suffix).add(rng.choice([" to ", " with "]))
        o, v, c = _q(rng, value)
        e.add(o).add(v, "VALUE").add(c)
    elif style == 6:  # In the T field, enter V
        e.add("In the ").add(field_name, "TARGET").add(rng.choice([" field", " box", ""])).add(", ")
        e.add(rng.choice(["enter", "type", "input"]), "ACT_FILL").add(" ")
        o, v, c = _q(rng, value)
        e.add(o).add(v, "VALUE").add(c)
    elif style == 7 and rng.random() < 0.35:  # quantity of a specific item
        item = rng.choice(PRODUCTS)
        label = rng.choice(["Quantity for", "Amount for", "Qty for", "Size for", "Note for"])
        e.add(rng.choice(["Set", "Change", "Update"]), "ACT_FILL").add(" ").add(
            f"{label} {item}", "TARGET"
        )
        e.add(" to ").add(str(rng.randint(1, 9)), "VALUE")
    elif style == 7:  # Search for V
        e.add(rng.choice(["Search for", "Search", "Look up"]), "ACT_FILL").add(" ")
        o, v, c = _q(rng, rng.choice(PRODUCTS + ["xyz123", "shoes", "red", "lamp"]))
        e.add(o).add(v, "VALUE").add(c)
    else:  # Clear T (and type V)
        e.add(rng.choice(["Clear", "Empty", "Delete the text in"]), "ACT_FILL").add(" ").add(
            _the(rng)
        ).add(field_name, "TARGET").add(suffix)


def _fill_many(rng: random.Random, e: Example) -> None:
    """Several fields in one step, with test data and optional explicit values."""
    fields = rng.sample(FIELDS, rng.randint(2, 4))
    style = rng.randrange(4)
    if style == 0:  # Fill in A, B and C with valid data
        e.add(rng.choice(VERB_FILL_WITH), "ACT_FILL").add(" ")
        for i, f in enumerate(fields):
            if i:
                e.add(", " if i < len(fields) - 1 else rng.choice([" and ", ", and "]))
            e.add(f, "TARGET")
        e.add(" with ").add(
            rng.choice(["valid data", "valid values", "test data", "valid information"]), "DATA"
        )
    elif style == 1:  # Fill in valid A, B, C and D 12345
        e.add(rng.choice(VERB_FILL_WITH), "ACT_FILL").add(" ").add(
            rng.choice(["valid", "correct", "any valid"]), "DATA"
        ).add(" ")
        for i, f in enumerate(fields):
            if i:
                e.add(", " if i < len(fields) - 1 else " and ")
            e.add(f, "TARGET")
        if rng.random() < 0.6:
            e.add(" ").add(_rand_value(rng), "VALUE")
    elif style == 2:  # Complete the G fields with valid data
        e.add(rng.choice(VERB_FILL_WITH + ["Fill in all"]), "ACT_FILL").add(" ").add(_the(rng, 0.7))
        e.add(
            f"{rng.choice(GROUPS)} {rng.choice(['fields', 'form', 'details', 'section'])}", "TARGET"
        )
        e.add(" with ").add(
            rng.choice(["valid data", "valid values", "correct data", "test data"]), "DATA"
        )
    else:  # Fill all G fields, using V as T
        e.add(
            rng.choice(["Fill all", "Fill in all", "Complete all", "Populate all"]), "ACT_FILL"
        ).add(" ")
        e.add(f"{rng.choice(GROUPS)} fields", "TARGET").add(
            rng.choice([", using ", " using ", ", with "])
        )
        o, v, c = _q(rng, _rand_value(rng), 0.3)
        e.add(o).add(v, "VALUE").add(c).add(rng.choice([" as ", " for ", " in "])).add(
            _the(rng, 0.3)
        ).add(rng.choice(FIELDS), "TARGET")


def _select(rng: random.Random, e: Example) -> None:
    name, options = rng.choice(list(SELECTS.items()))
    o, v, c = _q(rng, rng.choice(options))
    if rng.random() < 0.8:
        e.add(rng.choice(VERB_SELECT), "ACT_SELECT").add(" ").add(o).add(v, "VALUE").add(c)
        e.add(rng.choice([" from ", " in ", " from ", " on ", " as "])).add(_the(rng, 0.6)).add(
            name, "TARGET"
        ).add(rng.choice(SELECT_SUFFIX))
    else:
        e.add(rng.choice(["Change", "Set", "Switch"]), "ACT_FILL").add(" ").add(_the(rng, 0.4)).add(
            name, "TARGET"
        ).add(rng.choice(["", " option"])).add(" to ")
        e.add(o).add(v, "VALUE").add(c)


def _check(rng: random.Random, e: Example) -> None:
    box = rng.choice(CHECKBOXES)
    if rng.random() < 0.8:
        e.add(rng.choice(VERB_CHECK), "ACT_CHECK").add(" ").add(_the(rng, 0.6)).add(
            box, "TARGET"
        ).add(rng.choice(CHECK_SUFFIX))
    else:
        e.add(rng.choice(VERB_UNCHECK), "ACT_UNCHECK").add(" ").add(_the(rng, 0.6)).add(
            box, "TARGET"
        ).add(rng.choice(CHECK_SUFFIX))


def _uncheck_leave(rng: random.Random, e: Example) -> None:
    e.add("Leave", "ACT_UNCHECK").add(" ").add(_the(rng, 0.6)).add(rng.choice(CHECKBOXES), "TARGET")
    e.add(rng.choice(["", " checkbox", " box"])).add(
        rng.choice([" unchecked", " unticked", " empty"])
    )


def _navigate(rng: random.Random, e: Example) -> None:
    style = rng.randrange(5)
    if style <= 1:
        e.add(rng.choice(VERB_NAV), "ACT_NAVIGATE").add(" ")
        e.add(
            rng.choice(
                ["", "", "the login page ", "the application at ", "the site ", "the home page "]
            )
        ).add(_url(rng), "URL")
    elif style <= 3:
        e.add(rng.choice(VERB_NAV + ["Proceed to", "Return to"]), "ACT_NAVIGATE").add(" ").add(
            _the(rng, 0.7)
        )
        e.add(rng.choice(PAGES), "TARGET").add(rng.choice([" page", "", " page", " screen"]))
        if rng.random() < 0.2:
            e.add(rng.choice([" from the cart", " from the menu", " with no items in it"]))
    else:
        e.add(rng.choice(["Open", "Go to"]), "ACT_NAVIGATE").add(" ").add(
            rng.choice(
                [
                    "My account",
                    "the shopping cart",
                    "Settings",
                    "the cart",
                    "Orders",
                    "the dashboard",
                ]
            ),
            "TARGET",
        )


def _reload(rng: random.Random, e: Example) -> None:
    e.add(rng.choice(["Reload", "Refresh", "Reload", "Refresh"]), "ACT_RELOAD").add(
        rng.choice([" the page", "", " the browser", " the page"])
    )


def _observe(rng: random.Random, e: Example) -> None:
    e.add(rng.choice(VERB_OBSERVE), "ACT_OBSERVE").add(" ").add(_the(rng, 0.8))
    e.add(
        rng.choice(
            [
                "cart badge",
                "total",
                "page title",
                "error message",
                "product list",
                "counter",
                "notification",
                "header",
                "order summary",
                "price",
                "results",
                "top bar",
            ]
        )
    )
    e.add(rng.choice(["", "", " in the header", " on the page", " card"]))


ACTIONS = [
    (_click, 30),
    (_fill, 28),
    (_fill_many, 6),
    (_select, 9),
    (_check, 8),
    (_uncheck_leave, 2),
    (_navigate, 9),
    (_reload, 3),
    (_observe, 5),
]


def make_action(rng: random.Random) -> Example:
    e = Example("action")
    polite = rng.choice(PREFIX_POLITE)
    e.add(polite)
    fns, weights = zip(*ACTIONS, strict=True)
    first = rng.choices(fns, weights)[0]
    if first in (_click, _fill) and polite:
        # lower-case the verb after a prefix to vary casing
        sub = Example("action")
        first(rng, sub)
        sub.text = sub.text[0].lower() + sub.text[1:]
        _append(e, sub)
    else:
        first(rng, e)

    r = rng.random()
    if r < 0.18:  # second clause with its own verb
        e.add(rng.choice([" and ", ", then ", " and then ", " and "]))
        sub = Example("action")
        rng.choices(fns, weights)[0](rng, sub)
        sub.text = sub.text[0].lower() + sub.text[1:]
        _append(e, sub)
    elif r < 0.24 and first is _fill and e.text.split()[-1:] != []:
        # inherited verb: "Type 'a' in X and 'b' in Y" - "and" carries the action
        e.add(" ").add("and", "ACT_FILL").add(" ")
        o, v, c = _q(rng, _rand_value(rng))
        e.add(o).add(v, "VALUE").add(c).add(rng.choice([" in ", " into "])).add(_the(rng)).add(
            rng.choice(FIELDS), "TARGET"
        ).add(rng.choice(FIELD_SUFFIX))
    if rng.random() < 0.3:
        e.add(".")
    return e


def _append(e: Example, sub: Example) -> None:
    offset = len(e.text)
    e.text += sub.text
    e.spans.extend((s + offset, t + offset, lab) for s, t, lab in sub.spans)


# ----------------------------------------------------------------------------- expected


def make_expected(rng: random.Random) -> Example:
    e = Example("expected")
    style = rng.randrange(16)
    if style <= 3:  # quoted message
        msg = rng.choice(MESSAGES)
        lead = rng.choice(
            [
                "",
                "Error ",
                "Message ",
                "A message ",
                "Notification ",
                "Validation error ",
                "The text ",
                "An error saying ",
                "A notification saying ",
            ]
        )
        mark = rng.choice(["'", '"'])
        e.add(lead + mark).add(msg, "TEXT").add(mark + " " + rng.choice(SHOWN))
        if rng.random() < 0.15:
            e.add(rng.choice([" with an order number", " below the form", " at the top"]))
    elif style <= 5:  # unquoted message / item
        if rng.random() < 0.5:
            e.add(rng.choice(["", "", "The "])).add(rng.choice(MESSAGES), "TEXT").add(
                rng.choice([" message ", " error ", " notification ", " text ", " "])
                + rng.choice(SHOWN)
            )
        else:
            e.add(rng.choice(["", "Only "])).add(rng.choice(PRODUCTS), "TEXT").add(
                " "
                + rng.choice(
                    [
                        "is listed",
                        "is displayed",
                        "is shown in the results",
                        "appears in the list",
                        "is visible",
                    ]
                )
            )
    elif style == 6:  # two items
        a, b = rng.sample(PRODUCTS, 2)
        e.add(rng.choice(["", "Only "])).add(a, "TEXT").add(" and ").add(b, "TEXT").add(
            " " + rng.choice(SHOWN_PL)
        )
    elif style == 7 and rng.random() < 0.5:  # button / link text
        label = rng.choice(BUTTONS)
        mark = rng.choice(["'", '"', ""])
        form = rng.randrange(3)
        if form == 0:
            lead = rng.choice(
                ["Button text changes to ", "The button label changes to ", "Link text becomes "]
            )
            e.add(lead + mark).add(label, "TEXT").add(mark)
        elif form == 1:
            e.add(rng.choice(["A ", "An ", "The ", ""]) + mark).add(label, "TEXT")
            e.add(
                mark
                + rng.choice([" button", " link", " tab"])
                + " "
                + rng.choice(["is visible", "is displayed", "appears", "is shown"])
            )
        else:
            e.add(mark).add(label, "TEXT").add(
                mark + " " + rng.choice(["button is enabled", "button appears", "link is shown"])
            )
    elif style == 7:  # bare sentence
        e.add(rng.choice(MESSAGES), "TEXT")
    elif style == 8:  # user sees
        e.add(rng.choice(["User sees ", "The user sees ", "You see "]))
        mark = rng.choice(["", "'", '"'])
        e.add(mark).add(rng.choice(MESSAGES), "TEXT").add(mark)
    elif style <= 10:  # page
        page = rng.choice(PAGES)
        if rng.random() < 0.6:
            e.add(rng.choice(["", "The "])).add(
                page.capitalize() if rng.random() < 0.5 else page, "PAGE"
            )
            e.add(
                rng.choice([" page ", " form ", " screen ", " page "])
                + rng.choice(
                    ["is displayed", "opens", "is shown", "appears", "loads", "is still displayed"]
                )
            )
            if rng.random() < 0.15:
                # a UI element, not text to look for: left untagged
                e.add(" and the " + rng.choice(["top bar", "menu", "logo"]) + " is visible")
        else:
            e.add(
                rng.choice(
                    [
                        "User is redirected to the ",
                        "User is redirected back to the ",
                        "User lands on the ",
                        "The browser navigates to the ",
                    ]
                )
            ).add(page, "PAGE").add(rng.choice([" page", " screen", " form"]))
    elif style <= 12:  # element value
        el = (
            rng.choice(ELEMENTS)
            if rng.random() < 0.75
            else f"{rng.choice(PRODUCTS)} {rng.choice(['quantity', 'price', 'count', 'total'])}"
        )
        value = rng.choice(
            [
                str(rng.randint(0, 12)),
                f"${rng.randint(1, 300)}.{rng.randint(0, 99):02d}",
                f"€{rng.randint(1, 99)}.00",
                f"+{rng.randint(1, 99)} {rng.randint(10, 99)} {rng.randint(100, 999)} {rng.randint(1000, 9999)}",
            ]
        )
        e.add(rng.choice(["", "The ", ""])).add(el, "ETARGET").add(rng.choice(["", " field", ""]))
        e.add(
            " "
            + rng.choice(
                [
                    "shows",
                    "is",
                    "equals",
                    "displays",
                    "reads",
                    "still contains",
                    "contains",
                    "is now",
                    "changes to",
                ]
            )
            + " "
        ).add(value, "EVALUE")
    elif style <= 14:  # ordering
        item = rng.choice(PRODUCTS)
        if rng.random() < 0.6:
            e.add(item, "FIRST").add(
                " "
                + rng.choice(
                    [
                        "is the first product",
                        "appears first",
                        "is shown first",
                        "is at the top of the list",
                        "is the first item",
                        "comes first",
                    ]
                )
            )
        else:
            e.add(
                rng.choice(
                    [
                        "The first product is ",
                        "The first item is ",
                        "The top result is ",
                        "First in the list is ",
                    ]
                )
            ).add(item, "FIRST")
    else:  # nothing checkable
        e.add(
            rng.choice(
                [
                    "Everything works as expected",
                    "Nothing happens",
                    "No errors occur",
                    "The list is sorted by price",
                    "The page looks correct",
                    "System behaves normally",
                    "Data is saved",
                ]
            )
        )
    if rng.random() < 0.3:
        e.add(".")
    return e


def generate(n: int, seed: int = 0, expected_share: float = 0.32) -> list[Example]:
    rng = random.Random(seed)
    return [
        make_expected(rng) if rng.random() < expected_share else make_action(rng) for _ in range(n)
    ]


def write_jsonl(examples: list[Example], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for ex in examples:
            f.write(json.dumps(ex.to_json()) + "\n")
