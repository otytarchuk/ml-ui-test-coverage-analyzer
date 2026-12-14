"""Collect candidate elements from a live page for grounding.

Each candidate is tagged in the DOM with `data-tca-id` so the runner can act on the exact
element the grounder picked; a stable, human-readable selector is derived separately.
"""

import re

from pydantic import BaseModel

COLLECT_JS = r"""
() => {
  const INTERACTIVE = 'a[href], button, input:not([type=hidden]), select, textarea, ' +
    '[role=button], [role=link], [role=checkbox], [role=radio], [role=tab], [role=menuitem], ' +
    '[role=combobox], [role=textbox], summary';
  const EXTRA = '[data-testid], [id], [aria-label]';
  const clean = (s) => (s || '').replace(/\s+/g, ' ').trim();
  const visible = (el) => {
    const r = el.getBoundingClientRect();
    const st = getComputedStyle(el);
    return r.width > 0 && r.height > 0 && st.visibility !== 'hidden' && st.display !== 'none'
      && !el.closest('[hidden]');
  };
  const roleOf = (el) => {
    const explicit = el.getAttribute('role');
    if (explicit) return explicit;
    const tag = el.tagName.toLowerCase();
    if (tag === 'a') return 'link';
    if (tag === 'button' || tag === 'summary') return 'button';
    if (tag === 'select') return 'combobox';
    if (tag === 'textarea') return 'textbox';
    if (tag === 'input') {
      const t = (el.getAttribute('type') || 'text').toLowerCase();
      if (t === 'checkbox' || t === 'radio') return t;
      if (['submit', 'button', 'reset', 'image'].includes(t)) return 'button';
      if (t === 'search') return 'searchbox';
      if (t === 'number') return 'spinbutton';
      return 'textbox';
    }
    if (/^h[1-6]$/.test(tag)) return 'heading';
    return 'text';
  };
  const labelOf = (el) => {
    if (el.labels && el.labels.length) return clean([...el.labels].map(l => l.innerText).join(' '));
    const by = el.getAttribute('aria-labelledby');
    if (by) return clean(by.split(/\s+/).map(id => document.getElementById(id)?.innerText).join(' '));
    return '';
  };
  const contextOf = (el) => {
    const box = el.closest('article, tr, li, fieldset, form, section, header, nav');
    if (!box || box === el) return '';
    const heading = box.querySelector('h1, h2, h3, h4, legend, td');
    const owner = el.parentElement?.closest('[aria-label]');
    return clean([owner?.getAttribute('aria-label'), heading?.innerText,
                  box.tagName.toLowerCase()].filter(Boolean).join(' | ')).slice(0, 80);
  };

  document.querySelectorAll('[data-tca-id]').forEach(el => el.removeAttribute('data-tca-id'));
  const seen = new Set();
  const out = [];
  const els = [...document.querySelectorAll(INTERACTIVE), ...document.querySelectorAll(EXTRA)];
  for (const el of els) {
    if (seen.has(el) || !visible(el)) continue;
    if (['HTML', 'BODY', 'MAIN', 'SCRIPT', 'STYLE'].includes(el.tagName)) continue;
    seen.add(el);
    const id = String(out.length);
    el.setAttribute('data-tca-id', id);
    const r = el.getBoundingClientRect();
    const text = clean(el.innerText || el.textContent).slice(0, 120);
    out.push({
      tca_id: id,
      tag: el.tagName.toLowerCase(),
      role: roleOf(el),
      input_type: (el.getAttribute('type') || '').toLowerCase(),
      aria_label: clean(el.getAttribute('aria-label')),
      label: labelOf(el),
      placeholder: clean(el.getAttribute('placeholder')),
      text: el.tagName === 'SELECT' ? '' : text,
      value: 'value' in el && el.tagName !== 'BUTTON' ? String(el.value ?? '') : '',
      testid: el.getAttribute('data-testid') || '',
      elem_id: el.id || '',
      name_attr: el.getAttribute('name') || '',
      title: clean(el.getAttribute('title')),
      options: el.tagName === 'SELECT' ? [...el.options].map(o => clean(o.text)) : [],
      checked: el.checked === true,
      context: contextOf(el),
      x: Math.round(r.x), y: Math.round(r.y), w: Math.round(r.width), h: Math.round(r.height),
    });
  }
  return out;
}
"""

CLICK_ROLES = {"button", "link", "checkbox", "radio", "tab", "menuitem", "switch", "option"}
FILL_ROLES = {"textbox", "searchbox", "spinbutton", "combobox"}
SELECT_ROLES = {"combobox", "radio", "listbox"}
CHECK_ROLES = {"checkbox", "radio", "switch"}


def _humanize(identifier: str) -> str:
    return re.sub(r"[-_]+", " ", re.sub(r"([a-z])([A-Z])", r"\1 \2", identifier)).strip().lower()


class Candidate(BaseModel):
    tca_id: str
    tag: str
    role: str
    input_type: str = ""
    aria_label: str = ""
    label: str = ""
    placeholder: str = ""
    text: str = ""
    value: str = ""
    testid: str = ""
    elem_id: str = ""
    name_attr: str = ""
    title: str = ""
    options: list[str] = []
    checked: bool = False
    context: str = ""
    x: int = 0
    y: int = 0
    w: int = 0
    h: int = 0

    @property
    def name(self) -> str:
        """Approximate accessible name."""
        return self.aria_label or self.label or self.placeholder or self.text or self.title

    def describe(self) -> str:
        """Text the embedding model sees for this element."""
        parts = [f"{self.role}: {self.name}"]
        if self.label and self.label != self.name:
            parts.append(f"label {self.label}")
        if self.placeholder and self.placeholder != self.name:
            parts.append(f"placeholder {self.placeholder}")
        for ident in (self.testid, self.elem_id, self.name_attr):
            if ident and _humanize(ident) not in parts[0].lower():
                parts.append(_humanize(ident))
        if self.input_type in {"submit", "email", "tel", "password"}:
            parts.append(self.input_type)
        if self.options:
            parts.append("options " + ", ".join(self.options[:6]))
        return "; ".join(parts)

    def current_text(self) -> str:
        return self.value if self.tag in {"input", "textarea", "select"} else self.text

    def stable_selector(self) -> str:
        """Human-friendly Playwright locator, preferred order per the architecture doc."""
        if self.testid:
            return f'get_by_test_id("{self.testid}")'
        if self.role not in {"text", "heading"} and self.name:
            return f'get_by_role("{self.role}", name="{self.name}")'
        if self.label:
            return f'get_by_label("{self.label}")'
        if self.elem_id:
            return f'locator("#{self.elem_id}")'
        return f'locator("{self.tag}").filter(has_text="{self.text[:40]}")'
