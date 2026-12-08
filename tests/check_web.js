// Compare the browser predictor with sklearn on 30 real rows.
const fs = require("fs");
// Run from the repo root:  node tests/check_web.js
const root = require("path").resolve(__dirname, "..");
const app = require(root + "/docs/app.js");
const M = JSON.parse(fs.readFileSync(root + "/docs/model.json", "utf8"));
const chk = JSON.parse(fs.readFileSync(root + "/outputs/web_check.json", "utf8"));
let worst = 0;
chk.X.forEach((row, i) => {
  const inputs = {};
  M.input_columns.forEach((c, j) => { inputs[c] = row[j] === "" || row[j] === "nan" ? null : row[j]; });
  const x = app.toInternal(inputs, M);
  worst = Math.max(worst, Math.abs(app.treePredict(x, M) - chk.y[i]));
});
console.log("rows", chk.X.length, "max abs diff", worst);
// input checks
const bad = app.validate({ ward: "港区", area: "abc", age: "-3", walk: "", layout: "2LDK" }, M);
console.log(bad.errors);
const ok = app.validate({ ward: "世田谷区", station: "三軒茶屋", area: "60", age: "20", walk: "8", layout: "2LDK", renovated: "no", structure: "ＲＣ" }, M);
console.log(ok.errors, ok.warnings, Math.round(app.priceOf(ok.p, M).price));
