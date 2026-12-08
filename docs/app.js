/* Tokyo used-condo price calculator.
 * Runs the exported gradient-boosting model (model.json, made by src/export_web.py) in the browser.
 * The tree logic is the same as tree_predict() in src/export_web.py, which was checked against sklearn.
 */
"use strict";

var WARDS_EN = {
  "千代田区": "Chiyoda", "中央区": "Chuo", "港区": "Minato", "新宿区": "Shinjuku", "文京区": "Bunkyo",
  "台東区": "Taito", "墨田区": "Sumida", "江東区": "Koto", "品川区": "Shinagawa", "目黒区": "Meguro",
  "大田区": "Ota", "世田谷区": "Setagaya", "渋谷区": "Shibuya", "中野区": "Nakano", "杉並区": "Suginami",
  "豊島区": "Toshima", "北区": "Kita", "荒川区": "Arakawa", "板橋区": "Itabashi", "練馬区": "Nerima",
  "足立区": "Adachi", "葛飾区": "Katsushika", "江戸川区": "Edogawa"
};

/* ---------- model ---------- */
function treePredict(x, M) {
  var s = M.baseline;
  for (var k = 0; k < M.trees.length; k++) {
    var t = M.trees[k], i = 0;
    while (!t.leaf[i]) {
      var v = x[t.f[i]], left;
      if (v === null || v !== v) {
        left = t.m[i] === 1;
      } else if (t.c[i]) {
        var code = v | 0;
        var word = code < 256 ? t.bits[t.b[i]][code >> 5] : 0;
        left = ((word >>> (code & 31)) & 1) === 1;
      } else {
        left = v <= t.t[i];
      }
      i = left ? t.l[i] : t.r[i];
    }
    s += t.v[i];
  }
  return s;
}

/* inputs: object keyed by M.input_columns (numbers, category strings, or null = unknown) */
function toInternal(inputs, M) {
  var nCat = M.categories.length, x = new Array(M.order.length);
  for (var j = 0; j < M.order.length; j++) {
    var v = inputs[M.input_columns[M.order[j]]];
    if (j < nCat) {
      var idx = (v === null || v === undefined) ? -1 : M.categories[j].indexOf(String(v));
      x[j] = idx < 0 ? NaN : idx;
    } else {
      x[j] = (v === null || v === undefined || v === "") ? NaN : Number(v);
    }
  }
  return x;
}

/* p: property as entered on the page. Returns {price, unit, level, rel, parts} */
function priceOf(p, M) {
  var wardLevel = M.ward_level[p.ward];
  var st = (M.stations[p.ward] || {})[p.station];
  var n = st ? st[1] : 0;
  var stationRel = st ? (n / (n + M.k_shrink)) * (st[0] - wardLevel) : 0;
  var districtRel = (M.district[p.ward] || {})[p.district];
  var inputs = {
    "面積_㎡": p.area, "築年数": p.age, "駅距離_分": p.walk, "部屋数": p.rooms,
    "市区町村名": p.ward, "建物の構造": p.structure, "ward_lag": wardLevel,
    "station_rel_lag": stationRel, "station_n_log": Math.log(1 + n),
    "district_rel": districtRel === undefined ? 0 : districtRel,
    "改装済み": p.renovated, "間取り型": p.layoutType, "納戸あり": p.storage
  };
  var rel = treePredict(toInternal(inputs, M), M);
  var unit = Math.exp(wardLevel + rel) * 10000;          // yen per ㎡
  return { price: unit * p.area, unit: unit, wardUnit: Math.exp(wardLevel) * 10000, rel: rel,
           stationKnown: !!st, districtKnown: districtRel !== undefined };
}

/* ---------- input checks ---------- */
function numOrNull(s) {
  if (s === undefined || s === null || String(s).trim() === "") return null;
  var v = Number(String(s).replace(/,/g, "").trim());
  return isFinite(v) ? v : NaN;
}

function validate(raw, M) {
  var errors = [], warnings = [], p = {};
  if (!M.ward_level[raw.ward]) errors.push("Choose a ward.");
  p.ward = raw.ward;
  p.station = raw.station || null;
  p.district = raw.district || null;

  var area = numOrNull(raw.area);
  if (area === null) errors.push("Floor area is required (the price is ㎡ price × area).");
  else if (area !== area) errors.push("Floor area must be a number.");
  else if (area < 10 || area > 200) errors.push("Floor area must be between 10 and 200 ㎡ (the range the model was trained on).");
  else if (area < M.ranges["面積_㎡"][0] || area > M.ranges["面積_㎡"][1])
    warnings.push("Few sales of this size in the data; treat the estimate with extra caution.");
  p.area = area;

  var age = numOrNull(raw.age);
  if (age !== null) {
    if (age !== age) errors.push("Building age must be a number (or leave it blank if unknown).");
    else if (age < 0) errors.push("Building age cannot be negative.");
    else if (age > 80) errors.push("Building age above 80 years is outside the data.");
    else if (age > M.ranges["築年数"][1]) warnings.push("Very old building: few such sales in the data.");
  } else warnings.push("Building age unknown: the model treats it as missing, so the estimate is much less reliable (age is its most important input).");
  p.age = age;

  var walk = numOrNull(raw.walk);
  if (walk !== null) {
    if (walk !== walk) errors.push("Walk time must be a number of minutes (or leave it blank).");
    else if (walk < 0) errors.push("Walk time cannot be negative.");
    else if (walk > 120) errors.push("Walk time above 120 minutes is outside the data.");
    else if (walk > M.ranges["駅距離_分"][1]) warnings.push("Long walk: few such sales in the data.");
  }
  p.walk = walk;

  var lay = raw.layout || "";
  var m = /^(\d)(R|K|DK|LDK)$/.exec(lay);
  p.rooms = m ? Number(m[1]) : null;
  p.layoutType = m ? m[2] : (lay === "studio" ? "スタジオ" : null);
  if (lay === "studio") p.rooms = 1;
  p.storage = m ? (raw.storage ? 1 : 0) : null;
  if (p.area && p.rooms && p.area / p.rooms < 7)
    warnings.push("Very small area per room: please check the area and layout.");

  p.structure = raw.structure || null;
  p.renovated = raw.renovated === "yes" ? 1 : raw.renovated === "no" ? 0 : null;
  return { errors: errors, warnings: warnings, p: p };
}

if (typeof module !== "undefined") module.exports = { treePredict: treePredict, toInternal: toInternal, priceOf: priceOf, validate: validate };

/* ---------- page ---------- */
if (typeof document !== "undefined") {
  var M = null;
  var $ = function (id) { return document.getElementById(id); };
  var yen = function (v) { return "¥" + (v / 1e6).toFixed(1) + "M"; };
  var man = function (v) { return "¥" + (Math.round(v / 1e4) * 1e4).toLocaleString("en-US"); };

  function fillSelect(sel, items, first) {
    sel.innerHTML = "";
    if (first) { var o = document.createElement("option"); o.value = ""; o.textContent = first; sel.appendChild(o); }
    items.forEach(function (it) {
      var o = document.createElement("option"); o.value = it[0]; o.textContent = it[1]; sel.appendChild(o);
    });
  }

  function onWard() {
    var w = $("ward").value, st = M.stations[w] || {}, ds = M.district[w] || {};
    var stations = Object.keys(st).sort(function (a, b) { return st[b][1] - st[a][1]; })
      .map(function (s) { return [s, s + "  (" + st[s][1] + " sales)"]; });
    fillSelect($("station"), stations, "Other / not listed");
    fillSelect($("district"), Object.keys(ds).sort().map(function (d) { return [d, d]; }), "Not sure");
  }

  function run(ev) {
    if (ev) ev.preventDefault();
    var raw = {
      ward: $("ward").value, station: $("station").value, district: $("district").value,
      area: $("area").value, age: $("age").value, walk: $("walk").value,
      layout: $("layout").value, storage: $("storage").checked,
      structure: $("structure").value, renovated: $("renovated").value
    };
    var v = validate(raw, M), out = $("result");
    if (v.errors.length) {
      out.className = "result error";
      out.innerHTML = "<strong>Please fix:</strong><ul>" + v.errors.map(function (e) { return "<li>" + e + "</li>"; }).join("") + "</ul>";
      return;
    }
    var r = priceOf(v.p, M), b = M.band;
    var notes = v.warnings.slice();
    if (!r.stationKnown) notes.push("Station not in the recent sales data: the ward average is used instead.");
    out.className = "result";
    out.innerHTML =
      "<div class='price'>" + yen(r.price) + " <span class='sub'>(" + man(r.price) + ")</span></div>" +
      "<div class='range'>Typical range: <b>" + yen(r.price * b.q25) + " – " + yen(r.price * b.q75) + "</b> (half of test-period sales fell in this band) · " +
      "wider: " + yen(r.price * b.q10) + " – " + yen(r.price * b.q90) + " (80%)</div>" +
      "<div class='detail'>¥" + Math.round(r.unit / 1e3).toLocaleString("en-US") + "k per ㎡ · ward market level ¥" +
      Math.round(r.wardUnit / 1e3).toLocaleString("en-US") + "k per ㎡ for a standard unit · this unit " +
      (r.rel >= 0 ? "+" : "") + (100 * (Math.exp(r.rel) - 1)).toFixed(0) + "% vs. that level</div>" +
      (notes.length ? "<ul class='warn'>" + notes.map(function (n) { return "<li>" + n + "</li>"; }).join("") + "</ul>" : "");
  }

  fetch("model.json").then(function (r) { return r.json(); }).then(function (model) {
    M = model;
    var wards = Object.keys(M.ward_level).sort(function (a, b) { return WARDS_EN[a] < WARDS_EN[b] ? -1 : 1; })
      .map(function (w) { return [w, WARDS_EN[w] + " (" + w + ")"]; });
    fillSelect($("ward"), wards, null);
    $("ward").value = "世田谷区";
    onWard();
    $("ward").addEventListener("change", onWard);
    $("calc").addEventListener("submit", run);
    $("asof").textContent = M.as_of.replace("Q", " Q");
    $("calc-loading").style.display = "none";
    $("calc").style.display = "";
    run();
  }).catch(function () {
    $("calc-loading").textContent = "The calculator could not load its model file. Please reload the page.";
  });
}
