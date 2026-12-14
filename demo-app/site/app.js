// Demo Shop — a small hash-routed app under test. State lives in localStorage.
// Some elements have data-testid, many do not, so element grounding is not trivial.
// Seeded bugs are documented in demo-app/README.md (ground truth for evaluation).

const USERS = {
  standard_user: { password: "demo_pass123", locked: false, name: "Alex Doe" },
  locked_user: { password: "demo_pass123", locked: true, name: "Locked User" },
};

const PRODUCTS = [
  { id: 1, name: "Coffee Mug", category: "Kitchen", price: 12.5 },
  { id: 2, name: "Travel Backpack", category: "Bags", price: 59.0 },
  { id: 3, name: "Wireless Mouse", category: "Electronics", price: 24.99 },
  { id: 4, name: "Notebook A5", category: "Stationery", price: 6.0 },
  { id: 5, name: "USB-C Cable", category: "Electronics", price: 9.99 },
  { id: 6, name: "Water Bottle", category: "Kitchen", price: 18.0 },
];

const COUPONS = { SAVE10: 0.1, WELCOME5: 0.05 };
const SHIPPING = { standard: 4.99, express: 14.99 };

const store = {
  get(key, fallback) {
    try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; }
  },
  set(key, value) { localStorage.setItem(key, JSON.stringify(value)); },
};

const $ = (sel, root = document) => root.querySelector(sel);
let app = $("#app");
const money = (n) => `$${n.toFixed(2)}`;

function currentUser() { return store.get("session", null); }
function cart() { return store.get("cart", []); }
function saveCart(items) { store.set("cart", items); updateBadge(); }

function updateBadge() {
  const count = cart().reduce((sum, i) => sum + i.qty, 0);
  // BUG-4: the badge is not refreshed when the cart becomes empty.
  if (count > 0) $('[data-testid="cart-count"]').textContent = count;
}

function cartTotals() {
  const items = cart();
  const subtotal = items.reduce((s, i) => s + PRODUCTS.find((p) => p.id === i.id).price * i.qty, 0);
  const coupon = store.get("coupon", null);
  // BUG-2: discount is divided by 10 again, so SAVE10 gives 1% instead of 10%.
  const rate = coupon ? COUPONS[coupon] / (coupon === "SAVE10" ? 10 : 1) : 0;
  const discount = +(subtotal * rate).toFixed(2);
  return { subtotal, discount, total: subtotal - discount };
}

// ---------------------------------------------------------------- views

function loginView() {
  app.innerHTML = `
    <section class="card narrow">
      <h1>Sign in</h1>
      <form id="login-form" novalidate>
        <label for="username">Username</label>
        <input id="username" name="username" autocomplete="username">
        <label for="password">Password</label>
        <input id="password" name="password" type="password" autocomplete="current-password">
        <button class="primary" type="submit" data-testid="login-button">Log in</button>
        <p class="error" role="alert" hidden></p>
      </form>
    </section>`;
  $("#login-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const username = $("#username").value.trim();
    const password = $("#password").value;
    const err = $(".error");
    const fail = (msg) => { err.textContent = msg; err.hidden = false; };
    if (!username || !password) return fail("Username and password are required");
    const user = USERS[username];
    if (!user || user.password !== password) return fail("Invalid username or password");
    if (user.locked) return fail("This account has been locked");
    store.set("session", { username, name: user.name });
    location.hash = "#/products";
  });
}

function productsView() {
  const categories = [...new Set(PRODUCTS.map((p) => p.category))];
  app.innerHTML = `
    <h1>Products</h1>
    <div class="toolbar">
      <input type="search" placeholder="Search products" aria-label="Search products" id="search">
      <select id="category" aria-label="Category">
        <option value="">All categories</option>
        ${categories.map((c) => `<option>${c}</option>`).join("")}
      </select>
      <select data-testid="sort" aria-label="Sort by">
        <option value="name">Name (A to Z)</option>
        <option value="price-asc">Price (low to high)</option>
        <option value="price-desc">Price (high to low)</option>
      </select>
    </div>
    <div class="grid" id="product-list"></div>
    <p class="empty" id="no-results" hidden>No products found</p>`;

  const render = () => {
    const q = $("#search").value.trim();
    const cat = $("#category").value;
    const sort = $('[data-testid="sort"]').value;
    // BUG-1: search is case-sensitive ("mug" does not find "Coffee Mug").
    let list = PRODUCTS.filter((p) => p.name.includes(q) && (!cat || p.category === cat));
    list = [...list].sort((a, b) =>
      sort === "price-asc" ? a.price - b.price
        : sort === "price-desc" ? b.price - a.price
        : a.name.localeCompare(b.name));
    $("#product-list").innerHTML = list.map((p) => `
      <article class="card product">
        <h3>${p.name}</h3>
        <p>${p.category}</p>
        <p class="price">${money(p.price)}</p>
        <button class="secondary" data-add="${p.id}">Add to cart</button>
      </article>`).join("");
    $("#no-results").hidden = list.length > 0;
  };

  app.addEventListener("input", render);
  app.addEventListener("change", render);
  $("#product-list").addEventListener("click", (e) => {
    const id = Number(e.target.dataset.add);
    if (!id) return;
    const items = cart();
    const line = items.find((i) => i.id === id);
    if (line) line.qty += 1; else items.push({ id, qty: 1 });
    saveCart(items);
    e.target.textContent = "Added";
  });
  render();
}

function cartView() {
  const items = cart();
  if (!items.length) {
    app.innerHTML = `<h1>Your cart</h1><p class="empty">Your cart is empty</p>
      <a href="#/products">Continue shopping</a>`;
    return;
  }
  const { subtotal, discount, total } = cartTotals();
  app.innerHTML = `
    <h1>Your cart</h1>
    <section class="card">
      <table>
        <thead><tr><th>Product</th><th>Price</th><th>Quantity</th><th></th></tr></thead>
        <tbody>
          ${items.map((i) => {
            const p = PRODUCTS.find((x) => x.id === i.id);
            return `<tr>
              <td>${p.name}</td><td>${money(p.price)}</td>
              <td><input class="qty" type="number" min="1" value="${i.qty}"
                   aria-label="Quantity for ${p.name}" data-qty="${p.id}"></td>
              <td><button class="secondary" aria-label="Remove ${p.name}" data-remove="${p.id}">✕</button></td>
            </tr>`;
          }).join("")}
        </tbody>
      </table>
      <form id="coupon-form" class="toolbar" style="margin-top:16px">
        <input id="coupon" placeholder="Coupon code" aria-label="Coupon code">
        <button class="secondary" type="submit">Apply</button>
      </form>
      <p id="coupon-msg"></p>
      <div class="totals">
        <div>Subtotal: <span data-testid="subtotal">${money(subtotal)}</span></div>
        <div>Discount: <span id="discount">-${money(discount)}</span></div>
        <div><strong>Total: <span data-testid="total">${money(total)}</span></strong></div>
        <button class="primary" id="to-checkout">Proceed to checkout</button>
      </div>
    </section>`;

  app.querySelectorAll("[data-qty]").forEach((input) =>
    input.addEventListener("change", () => {
      const qty = Math.max(1, parseInt(input.value, 10) || 1);
      saveCart(cart().map((i) => (i.id === Number(input.dataset.qty) ? { ...i, qty } : i)));
      cartView();
    }));
  app.querySelectorAll("[data-remove]").forEach((btn) =>
    btn.addEventListener("click", () => {
      saveCart(cart().filter((i) => i.id !== Number(btn.dataset.remove)));
      cartView();
    }));
  $("#coupon-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const code = $("#coupon").value.trim().toUpperCase();
    if (!COUPONS[code]) {
      $("#coupon-msg").className = "error";
      $("#coupon-msg").textContent = "Coupon code is not valid";
      return;
    }
    store.set("coupon", code);
    cartView();
    $("#coupon-msg").className = "success";
    $("#coupon-msg").textContent = `Coupon ${code} applied`;
  });
  $("#to-checkout").addEventListener("click", () => { location.hash = "#/checkout"; });
}

function checkoutView() {
  if (!cart().length) { location.hash = "#/cart"; return; }
  const { total } = cartTotals();
  app.innerHTML = `
    <h1>Checkout</h1>
    <form class="card" id="checkout-form" novalidate>
      <label for="full-name">Full name</label>
      <input id="full-name" name="fullName">
      <label for="address">Street address</label>
      <input id="address" name="address">
      <label for="city">City</label>
      <input id="city" name="city">
      <label for="zip">ZIP code</label>
      <input id="zip" name="zip" inputmode="numeric">
      <label for="shipping">Shipping method</label>
      <select id="shipping" name="shipping">
        <option value="standard">Standard (${money(SHIPPING.standard)})</option>
        <option value="express">Express (${money(SHIPPING.express)})</option>
      </select>
      <fieldset style="margin-top:12px;border:0;padding:0">
        <legend>Payment method</legend>
        <label><input type="radio" name="payment" value="card" checked style="width:auto"> Credit card</label>
        <label><input type="radio" name="payment" value="invoice" style="width:auto"> Invoice</label>
      </fieldset>
      <label style="margin-top:12px"><input type="checkbox" id="terms" style="width:auto">
        I agree to the terms and conditions</label>
      <p>Order total: <strong id="order-total">${money(total + SHIPPING.standard)}</strong></p>
      <button class="primary" type="submit">Place order</button>
      <p class="error" role="alert" hidden></p>
    </form>`;

  $("#shipping").addEventListener("change", (e) => {
    $("#order-total").textContent = money(total + SHIPPING[e.target.value]);
  });
  $("#checkout-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const err = $(".error");
    const fail = (msg) => { err.textContent = msg; err.hidden = false; };
    const required = ["full-name", "address", "city", "zip"];
    if (required.some((id) => !$(`#${id}`).value.trim())) return fail("Please fill in all required fields");
    if (!/^\d{5}$/.test($("#zip").value.trim())) return fail("ZIP code must be 5 digits");
    if (!$("#terms").checked) return fail("You must accept the terms and conditions");
    const orderId = `DS-${Math.floor(100000 + Math.random() * 900000)}`;
    store.set("lastOrder", orderId);
    store.set("coupon", null);
    saveCart([]);
    location.hash = "#/confirmation";
  });
}

function confirmationView() {
  app.innerHTML = `
    <section class="card narrow">
      <h1>Thank you for your order!</h1>
      <p>Your order number is <strong data-testid="order-number">${store.get("lastOrder", "")}</strong>.</p>
      <a href="#/products">Continue shopping</a>
    </section>`;
}

function accountView() {
  const user = currentUser();
  const profile = store.get("profile", { name: user.name, email: `${user.username}@example.com`, phone: "" });
  app.innerHTML = `
    <h1>My account</h1>
    <form class="card" id="profile-form" novalidate>
      <h2>Profile</h2>
      <label for="p-name">Display name</label>
      <input id="p-name" value="${profile.name}">
      <label for="p-email">Email</label>
      <input id="p-email" type="email" value="${profile.email}">
      <label for="p-phone">Phone number</label>
      <input id="p-phone" type="tel" value="${profile.phone}">
      <button class="primary" type="submit">Save changes</button>
      <p id="profile-msg"></p>
    </form>`;
  $("#profile-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const msg = $("#profile-msg");
    const email = $("#p-email").value.trim();
    if (!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(email)) {
      msg.className = "error";
      msg.textContent = "Please enter a valid email address";
      return;
    }
    // BUG-3: the phone number is not persisted (success is shown anyway).
    store.set("profile", { name: $("#p-name").value.trim(), email, phone: profile.phone });
    msg.className = "success";
    msg.textContent = "Profile updated";
  });
}

// ---------------------------------------------------------------- router

const ROUTES = {
  "#/login": loginView,
  "#/products": productsView,
  "#/cart": cartView,
  "#/checkout": checkoutView,
  "#/confirmation": confirmationView,
  "#/account": accountView,
};

function route() {
  const hash = location.hash || "#/login";
  const loggedIn = Boolean(currentUser());
  if (!loggedIn && hash !== "#/login") { location.hash = "#/login"; return; }
  if (loggedIn && hash === "#/login") { location.hash = "#/products"; return; }
  $(".topbar").hidden = !loggedIn;
  // Re-create <main> so listeners from the previous view are dropped.
  const fresh = app.cloneNode(false);
  app.replaceWith(fresh);
  app = fresh;
  (ROUTES[hash] || productsView)();
  updateBadge();
}

$("#logout").addEventListener("click", () => {
  localStorage.removeItem("session");
  location.hash = "#/login";
});
window.addEventListener("hashchange", route);
route();
