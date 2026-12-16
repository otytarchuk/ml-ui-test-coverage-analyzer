"""Synthetic web pages with known answers, for training the element ranker.

Each page is random HTML assembled from common UI parts: a header with text and icon-only
links, product cards with the same button repeated per card, data tables with row actions,
forms (labels, placeholders, aria-labels or just ids), settings toggles and totals. Every
query names an element the way a manual test step would ("Save the profile", "basket
icon", "Delete" in the row for a person), and the element it means carries `data-gold`.
The collector renders the page in Chromium, reads candidates with the runner's own
COLLECT_JS and records which candidate is the gold one; `data-gold` never reaches features.

None of the demo shop's labels or product names are used, so the demo stays a fair test.
"""

import html
import json
import random
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Labels the demo shop uses: never generated, so the demo gold set measures generalisation.
DEMO_LABELS = {
    "username", "password", "log in", "log out", "search products", "category", "sort by",
    "add to cart", "coupon code", "apply", "proceed to checkout", "full name", "street address",
    "city", "zip code", "shipping method", "credit card", "invoice", "place order",
    "save changes", "my account", "products", "shopping cart", "continue shopping",
    "display name", "email", "phone number", "demo shop", "payment method",
    "coffee mug", "travel backpack", "wireless mouse", "notebook a5", "usb-c cable",
    "water bottle",
}  # fmt: skip


@dataclass
class Query:
    kind: str  # click | fill | select | check | uncheck | assert
    target: str
    gold: str  # data-gold key of the intended element
    context: str = ""
    value: str = ""


@dataclass
class SynthPage:
    html: str
    queries: list[Query] = field(default_factory=list)


# ----------------------------------------------------------------------------- vocabulary

NAV = [
    "Dashboard", "Reports", "Projects", "Orders", "Messages", "Team", "Billing", "Library",
    "Events", "Inventory", "Customers", "Invoices", "Analytics", "Blog", "Docs", "Pricing",
    "Support", "Careers", "About us", "Downloads", "Home", "Catalog", "Deals", "Gift cards",
    "Account settings", "Profile settings", "My profile", "Preferences", "Your details",
    "Saved items", "Order history", "Wishlist", "Contact", "Store locator",
]  # fmt: skip

# (glyph, aria-label, ways a tester refers to it)
ICONS = [
    ("🔔", "Notifications", ["bell icon", "notifications icon", "notification bell"]),
    ("⚙", "Settings", ["gear icon", "settings icon", "cog icon"]),
    ("🧺", "Shopping basket", ["basket icon", "basket", "basket link"]),
    ("👜", "Shopping bag", ["bag icon", "bag", "shopping bag icon"]),
    ("👤", "Profile", ["profile icon", "user icon", "avatar"]),
    ("❤", "Favorites", ["heart icon", "favorites icon", "favourites"]),
    ("✉", "Inbox", ["mail icon", "envelope icon", "inbox icon"]),
    ("❓", "Help", ["help icon", "question mark icon"]),
    ("☰", "Main menu", ["menu icon", "hamburger menu", "burger icon"]),
    ("🏠", "Home page", ["home icon", "house icon"]),
    ("🖨", "Print", ["print icon", "printer icon"]),
    ("🌐", "Language", ["globe icon", "language icon"]),
]

ITEMS = [
    "Blue Kettle", "Desk Lamp", "Yoga Mat", "Rain Jacket", "Garden Hose", "Chef Knife",
    "Bluetooth Speaker", "Running Shoes", "Wool Scarf", "Phone Stand", "Tea Set",
    "Camping Stove", "Laptop Sleeve", "Bike Helmet", "Frying Pan", "Photo Frame",
    "Pocket Torch", "Sun Hat", "Cutting Board", "Plant Pot", "Alarm Clock", "Pillow Case",
    "Board Game", "Hand Cream", "Puzzle Box", "Travel Mug", "Mesh Router", "Drawing Pad",
]  # fmt: skip
PEOPLE = [
    "Ann Lee", "Omar Diaz", "Mia Chen", "Lukas Novak", "Priya Shah", "Tom Walsh", "Ines Costa",
    "Kai Muller", "Sara Kim", "Noah Byrne", "Lena Petrova", "Jon Ortiz",
]  # fmt: skip

# Card buttons repeated once per card: (label, paraphrases, aria template)
CARD_BUTTONS = [
    ("Add to basket", ["add to basket", "Add to basket button"], "Add {item} to basket"),
    ("Add to bag", ["add to bag", "Add to bag button"], "Add {item} to bag"),
    ("Buy now", ["buy now", "Buy"], "Buy {item}"),
    ("View details", ["view details", "details"], "View {item}"),
    ("Add to wishlist", ["add to wishlist", "wishlist"], "Save {item} to wishlist"),
    ("Book now", ["book now", "book"], "Book {item}"),
]
ROW_ACTIONS = [
    ("Edit", "✏", ["Edit", "edit", "pencil icon"], "Edit {who}"),
    ("Delete", "🗑", ["Delete", "delete", "trash icon"], "Delete {who}"),
    ("Remove", "✕", ["Remove", "remove", "remove icon"], "Remove {who}"),
    ("View", "👁", ["View", "view", "eye icon"], "View {who}"),
]

# Text fields: (label, id, input type, how testers name it)
FIELDS = [
    ("Email address", "email", "email", ["Email address", "email", "e-mail", "email field"]),
    ("Work email", "work-email", "email", ["work email", "Work email"]),
    ("First name", "first-name", "text", ["First name", "first name", "given name"]),
    ("Last name", "last-name", "text", ["Last name", "surname", "family name"]),
    ("Mobile", "mobile", "tel", ["mobile", "Mobile number", "telephone", "phone"]),
    ("Company", "company", "text", ["Company", "company name", "organisation"]),
    ("Street", "street", "text", ["Street", "street", "address line"]),
    ("Postal code", "postcode", "text", ["Postal code", "postcode", "zip", "post code"]),
    ("Town", "town", "text", ["Town", "town or city", "town field"]),
    ("Message", "message", "textarea", ["Message", "message", "comments", "your message"]),
    ("Website", "website", "url", ["Website", "homepage url", "website field"]),
    ("Promo code", "promo", "text", ["Promo code", "voucher", "discount code", "promo"]),
    ("Login", "login", "text", ["Login", "user name", "login name", "account name"]),
    ("New password", "new-password", "password", ["New password", "new password"]),
    ("Confirm password", "confirm-password", "password", ["Confirm password", "repeat password"]),
    ("Account password", "account-password", "password", ["account password", "Account password"]),
    ("Nickname", "nickname", "text", ["Nickname", "nickname", "screen name", "handle"]),
    ("Job title", "job-title", "text", ["Job title", "role", "position"]),
    ("Card holder", "card-holder", "text", ["Card holder", "cardholder name", "name on card"]),
    ("Quantity", "qty", "number", ["Quantity", "qty", "amount"]),
    ("Birthday", "birthday", "text", ["Birthday", "date of birth"]),
    ("Search the catalog", "q", "search", ["search", "search box", "Search field"]),
]  # fmt: skip
SELECTS = [
    ("Country", "country", ["Ireland", "Poland", "Spain", "Canada", "Japan"], ["Country", "country"]),
    ("Language", "lang", ["English", "Polish", "Spanish", "German"], ["Language", "language"]),
    ("Plan", "plan", ["Free", "Pro", "Team", "Enterprise"], ["Plan", "plan", "subscription plan"]),
    ("Delivery speed", "delivery", ["Economy", "Next day", "Same day"], ["delivery speed", "delivery option", "Delivery"]),
    ("Order", "order-by", ["Newest first", "Oldest first", "Price ascending"], ["sorting", "sort order", "order"]),
    ("Time zone", "tz", ["UTC", "CET", "PST"], ["time zone", "timezone"]),
    ("Size", "size", ["Small", "Medium", "Large"], ["size", "Size"]),
]  # fmt: skip
CHECKS = [
    ("I accept the privacy policy", "privacy", ["privacy policy", "accept privacy policy"]),
    ("Subscribe to the newsletter", "newsletter", ["newsletter", "newsletter checkbox"]),
    ("Remember me", "remember", ["Remember me", "remember me checkbox"]),
    ("Send me product updates", "updates", ["product updates", "updates"]),
    ("Email notifications", "email-notify", ["email notifications", "Email notifications toggle"]),
    ("Dark mode", "dark-mode", ["dark mode", "Dark mode switch"]),
    ("Two-factor authentication", "twofa", ["two-factor authentication", "2FA"]),
    ("Make my profile public", "public", ["public profile", "make profile public"]),
]  # fmt: skip
RADIOS = [
    ("Billing period", "period", ["Monthly", "Yearly"], "{opt} billing"),
    ("Delivery", "dl", ["Home delivery", "Pick up in store"], "{opt}"),
    ("Pay by", "pay", ["Bank transfer", "PayPal", "Debit card"], "{opt} payment"),
    ("Contact me by", "contact-by", ["E-mail", "Telephone", "Post"], "contact by {opt}"),
]  # fmt: skip

# Form kinds: (heading noun, submit label, ways testers say "submit")
FORMS = [
    ("Contact us", "Send message", ["Send message", "Send", "Submit the form", "send the message", "Submit contact form"]),
    ("Create your account", "Create account", ["Create account", "Register", "Sign up", "Submit registration form"]),
    ("Sign in", "Sign in", ["Sign in", "Login", "Submit login form", "Sign in button"]),
    ("Profile", "Save", ["Save", "Save the profile", "Save profile", "Save the form"]),
    ("Preferences", "Apply changes", ["Apply changes", "Save the preferences", "Save preferences", "Apply"]),
    ("Your details", "Update details", ["Update details", "Save the details", "Update", "Save details"]),
    ("Settings", "Save settings", ["Save settings", "Save the settings", "Save", "Submit settings"]),
    ("Newsletter", "Subscribe", ["Subscribe", "Sign up for the newsletter", "subscribe button"]),
    ("Payment", "Pay now", ["Pay now", "Pay", "Submit payment", "Confirm payment"]),
    ("Book a demo", "Request demo", ["Request demo", "Book the demo", "Submit request"]),
    ("Account", "Confirm changes", ["Confirm changes", "Save the account", "Save account", "Confirm"]),
    ("Feedback", "Send feedback", ["Send feedback", "Submit feedback", "Send"]),
]  # fmt: skip
SECONDARY = ["Cancel", "Reset", "Back", "Clear form", "Discard"]
SUMMARIES = [
    ("Grand total", "grand-total", ["grand total", "total"], "${:.2f}"),
    ("Subtotal", "sub-total", ["subtotal", "sub total"], "${:.2f}"),
    ("Balance", "balance", ["balance", "account balance"], "${:.2f}"),
    ("Status", "order-status", ["status", "order status"], None),
    ("Reference", "reference", ["reference", "order reference", "reference number"], None),
    ("Items in basket", "basket-count", ["basket count", "basket badge", "number of items"], "{}"),
]  # fmt: skip

CSS = """
* { box-sizing: border-box; } body { margin: 0; font-family: sans-serif; }
header { display: flex; justify-content: space-between; align-items: center; padding: 12px 24px;
  background: #234; color: #fff; } header a, header button { color: #fff; margin-left: 14px; }
main { max-width: 980px; margin: 20px auto; padding: 0 16px; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 14px; }
article { border: 1px solid #ccc; padding: 12px; border-radius: 6px; }
label { display: block; margin: 10px 0 4px; } input, select, textarea { width: 100%; padding: 6px; }
input[type=checkbox], input[type=radio] { width: auto; }
table { width: 100%; border-collapse: collapse; } td, th { padding: 6px; border-bottom: 1px solid #ddd; }
footer { padding: 20px; background: #eee; } footer a { margin-right: 12px; }
aside { float: right; width: 220px; }
"""


def _esc(s: str) -> str:
    return html.escape(s, quote=True)


class _Page:
    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.parts: list[str] = []
        self.queries: list[Query] = []
        self._n = 0

    def key(self) -> str:
        self._n += 1
        return f"g{self._n}"

    def say(self, options: list[str]) -> str:
        text = self.rng.choice(options)
        return text.lower() if self.rng.random() < 0.3 else text

    def q(self, kind: str, target: str, gold: str, context: str = "", value: str = "") -> None:
        self.queries.append(Query(kind, target, gold, context, value))


# ----------------------------------------------------------------------------- components


def _header(p: _Page, focus: str | None) -> str:
    rng = p.rng
    brand = rng.choice(["Acme", "Northwind", "Brightside", "Lumen", "Harbor", "Quill", "Atlas"])
    links = rng.sample(NAV, rng.randint(2, 6))
    if focus and focus not in links and focus.lower() not in DEMO_LABELS and rng.random() < 0.7:
        links.append(focus)  # a nav link that shares words with the form (hard negative)
    icons = rng.sample(ICONS, rng.randint(1, 4))
    out = [f'<a href="#/" class="brand">{brand}</a><nav aria-label="Main">']
    for name in links:
        k = p.key()
        out.append(
            f'<a href="#/{_esc(name.lower().replace(" ", "-"))}" data-gold="{k}">{_esc(name)}</a>'
        )
        if rng.random() < 0.15:
            p.q("click", p.say([name, f"{name} link", f"{name} tab"]), k)
    for glyph, label, refs in icons:
        k = p.key()
        badge = f' <span class="badge">{rng.randint(0, 9)}</span>' if rng.random() < 0.4 else ""
        out.append(
            f'<a href="#/{label.split()[-1].lower()}" aria-label="{label}" data-gold="{k}">{glyph}{badge}</a>'
        )
        if rng.random() < 0.6:
            p.q("click", p.say(refs + [label]), k)
    out.append("</nav>")
    if rng.random() < 0.6:
        k = p.key()
        label = rng.choice(["Sign out", "Logout", "Exit"])
        out.append(f'<button type="button" id="signout" data-gold="{k}">{label}</button>')
        if rng.random() < 0.3:
            p.q("click", p.say([label, "sign out", "log off"]), k)
    return "<header>" + "".join(out) + "</header>"


def _cards(p: _Page) -> str:
    rng = p.rng
    items = rng.sample(ITEMS, rng.randint(3, 8))
    label, paraphrases, aria = rng.choice(CARD_BUTTONS)
    use_aria = rng.random() < 0.3
    second = rng.random() < 0.4
    out = [
        f"<h2>{rng.choice(['Popular', 'New arrivals', 'Recommended', 'Our picks'])}</h2><div class=grid>"
    ]
    keys = {}
    for item in items:
        k, k2 = p.key(), p.key()
        keys[item] = (k, k2)
        attr = f' aria-label="{_esc(aria.format(item=item))}"' if use_aria else ""
        extra = (
            f' <a href="#/item/{rng.randint(1, 99)}" data-gold="{k2}">Details</a>' if second else ""
        )
        out.append(
            f"<article><h3>{item}</h3><p>${rng.randint(3, 120)}.{rng.randint(0, 99):02d}</p>"
            f'<button data-gold="{k}"{attr}>{label}</button>{extra}</article>'
        )
    out.append("</div>")
    for item in rng.sample(items, min(len(items), rng.randint(1, 3))):
        k, k2 = keys[item]
        r = rng.random()
        if r < 0.55:
            p.q("click", p.say(paraphrases + [label]), k, context=item)
        elif r < 0.75 and use_aria:
            p.q("click", aria.format(item=item), k)
        elif second:
            p.q("click", p.say(["Details", "details link"]), k2, context=item)
        else:
            p.q("click", label, k, context=item)
    return "".join(out)


def _table(p: _Page) -> str:
    rng = p.rng
    people = rng.sample(PEOPLE, rng.randint(2, 6))
    actions = rng.sample(ROW_ACTIONS, rng.randint(1, 3))
    icon_style = rng.random() < 0.5
    out = ["<h2>Members</h2><table><tr><th>Name</th><th>Role</th><th></th></tr>"]
    keys: dict[tuple[str, str], str] = {}
    for who in people:
        cells = []
        for label, glyph, _, aria in actions:
            k = p.key()
            keys[(who, label)] = k
            if icon_style:
                cells.append(
                    f'<button aria-label="{_esc(aria.format(who=who))}" data-gold="{k}">{glyph}</button>'
                )
            else:
                cells.append(f'<button data-gold="{k}">{label}</button>')
        role = rng.choice(["Admin", "Editor", "Viewer"])
        out.append(f"<tr><td>{who}</td><td>{role}</td><td>{' '.join(cells)}</td></tr>")
    out.append("</table>")
    for _ in range(rng.randint(1, 2)):
        who = rng.choice(people)
        label, _, refs, aria = rng.choice(actions)
        k = keys[(who, label)]
        if icon_style and rng.random() < 0.5:
            p.q("click", aria.format(who=who), k)
        else:
            p.q("click", p.say(refs), k, context=who)
    return "".join(out)


def _field_html(p: _Page, label: str, ident: str, typ: str, k: str) -> str:
    rng = p.rng
    style = rng.random()
    tag_open = "<textarea" if typ == "textarea" else f'<input type="{typ}"'
    tag_close = "></textarea>" if typ == "textarea" else ">"
    name = f' name="{ident.replace("-", "_")}"' if rng.random() < 0.6 else ""
    if style < 0.55:
        return f'<label for="{ident}">{label}</label>{tag_open} id="{ident}"{name} data-gold="{k}"{tag_close}'
    if style < 0.75:
        return f'{tag_open} id="{ident}"{name} placeholder="{label}" data-gold="{k}"{tag_close}'
    if style < 0.9:
        return f'{tag_open} aria-label="{label}"{name} data-gold="{k}"{tag_close}'
    # No visible label at all, only an id / name attribute
    return f'<span>{label}</span>{tag_open} id="{ident}"{name} data-gold="{k}"{tag_close}'


def _form(p: _Page, form: tuple) -> str:
    rng = p.rng
    heading, submit, submit_refs = form
    out = [f"<section><h2>{heading}</h2><form onsubmit='return false'>"]
    fields = rng.sample(FIELDS, rng.randint(2, 6))
    for label, ident, typ, refs in fields:
        k = p.key()
        out.append(_field_html(p, label, ident, typ, k))
        if rng.random() < 0.6:
            value = rng.choice(["hello", "42", "Jane", "test@example.org", "A1B 2C3"])
            p.q("fill", p.say(refs), k, value=value)
    if rng.random() < 0.6:
        label, ident, options, refs = rng.choice(SELECTS)
        k = p.key()
        opts = "".join(f"<option>{o}</option>" for o in options)
        attr = f'aria-label="{label}"' if rng.random() < 0.3 else f'id="{ident}"'
        lab = "" if "aria-label" in attr else f'<label for="{ident}">{label}</label>'
        out.append(f'{lab}<select {attr} data-gold="{k}">{opts}</select>')
        if rng.random() < 0.7:
            p.q("select", p.say(refs), k, value=rng.choice(options))
    for label, ident, refs in rng.sample(CHECKS, rng.randint(0, 2)):
        k = p.key()
        if rng.random() < 0.5:
            out.append(
                f'<label><input type="checkbox" id="{ident}" data-gold="{k}"> {label}</label>'
            )
        else:
            out.append(
                f'<input type="checkbox" id="{ident}" data-gold="{k}"><label for="{ident}">{label}</label>'
            )
        if rng.random() < 0.6:
            p.q(rng.choice(["check", "check", "uncheck"]), p.say(refs), k)
    if rng.random() < 0.35:
        legend, name, options, ref = rng.choice(RADIOS)
        out.append(f"<fieldset><legend>{legend}</legend>")
        keys = []
        for opt in options:
            k = p.key()
            keys.append(k)
            out.append(
                f'<label><input type="radio" name="{name}" value="{opt.lower()}" data-gold="{k}"> {opt}</label>'
            )
        out.append("</fieldset>")
        i = rng.randrange(len(options))
        p.q(rng.choice(["click", "check"]), ref.format(opt=options[i]), keys[i])
    k = p.key()
    submit_id = rng.choice(
        ["", ' id="submit"', f' data-testid="{submit.lower().replace(" ", "-")}"']
    )
    out.append(f'<button type="submit"{submit_id} data-gold="{k}">{submit}</button>')
    if rng.random() < 0.5:
        out.append(f'<button type="button">{rng.choice(SECONDARY)}</button>')
    if rng.random() < 0.85:
        p.q("click", p.say(submit_refs), k)
    out.append("</form></section>")
    return "".join(out)


def _summary(p: _Page) -> str:
    rng = p.rng
    out = ["<aside>"]
    for label, ident, refs, fmt in rng.sample(SUMMARIES, rng.randint(2, 4)):
        k = p.key()
        if fmt is None:
            value = rng.choice(["Shipped", "Pending", "Paid", f"R-{rng.randint(1000, 9999)}"])
        elif "$" in fmt:
            value = fmt.format(rng.uniform(1, 500))
        else:
            value = fmt.format(rng.randint(0, 9))
        attr = f'data-testid="{ident}"' if rng.random() < 0.6 else f'id="{ident}"'
        out.append(f'<div>{label}: <span {attr} data-gold="{k}">{value}</span></div>')
        if rng.random() < 0.6:
            p.q("assert", p.say(refs), k)
    out.append("</aside>")
    return "".join(out)


def _footer(p: _Page) -> str:
    links = p.rng.sample(
        ["Privacy", "Terms of use", "Cookies", "Imprint", "Status", "Jobs", "Press"], 3
    )
    return "<footer>" + "".join(f'<a href="#/{x.lower()}">{x}</a>' for x in links) + "</footer>"


def generate_page(rng: random.Random) -> SynthPage:
    p = _Page(rng)
    forms = rng.sample(FORMS, rng.randint(0, 2))
    focus = None
    if forms and rng.random() < 0.6:
        # Nav link named after the form ("My profile" next to a profile form's Save button)
        noun = forms[0][0].split()[-1]
        focus = rng.choice([f"My {noun.lower()}", f"{noun} page", noun, f"{noun} settings"])
    body = [
        _header(p, focus),
        "<main>",
        f"<h1>{rng.choice(['Welcome', 'Overview', 'Shop', 'Account', 'Team'])}</h1>",
    ]
    blocks = [lambda: _cards(p), lambda: _table(p), lambda: _summary(p)]
    blocks += [lambda f=f: _form(p, f) for f in forms]
    chosen = [b for b in blocks if rng.random() < 0.65] or [blocks[0]]
    rng.shuffle(chosen)
    if rng.random() < 0.3:
        body.append('<div id="content-wrapper"><p id="intro">Lorem ipsum dolor sit amet.</p></div>')
    body += [b() for b in chosen]
    body += ["</main>", _footer(p)]
    page_html = (
        f"<!doctype html><html><head><style>{CSS}</style></head><body>{''.join(body)}</body></html>"
    )
    return SynthPage(page_html, p.queries)


# ----------------------------------------------------------------------------- collector

GOLD_JS = """() => [...document.querySelectorAll('[data-gold][data-tca-id]')]
  .map(el => [el.getAttribute('data-gold'), el.getAttribute('data-tca-id')])"""


def collect(n_pages: int, out: Path, seed: int = 0) -> int:
    """Render `n_pages` synthetic pages and write one JSON line per grounding decision."""
    from playwright.sync_api import sync_playwright

    from tca.executor.dom import COLLECT_JS

    rng = random.Random(seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with sync_playwright() as pw, out.open("w") as fh:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        for i in range(n_pages):
            synth = generate_page(rng)
            page.set_content(synth.html)
            candidates = page.evaluate(COLLECT_JS)
            gold = dict(page.evaluate(GOLD_JS))
            for c in candidates:
                c.pop("data_gold", None)
            for q in synth.queries:
                if q.gold not in gold:
                    continue
                row = {"page": i, **asdict(q), "gold": gold[q.gold], "candidates": candidates}
                fh.write(json.dumps(row) + "\n")
                rows += 1
        browser.close()
    return rows


def iter_rows(path: Path) -> Iterator[dict]:
    with path.open() as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)
