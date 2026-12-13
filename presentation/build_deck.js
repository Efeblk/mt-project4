// Builds presentation/stray_p4_tr_ka.pptx (2-minute talk, 5 slides).
// Every number is copied from docs/results.md and docs/error_analysis.md (2026-12-13).
//   NODE_PATH=<folder with pptxgenjs> node presentation/build_deck.js
//   node <pptx skill>/scripts/apply_theme.js presentation/stray_p4_tr_ka.pptx presentation/theme.json
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const OUT = path.join(__dirname, "stray_p4_tr_ka.pptx");
const THEME = {
  name: "Stray TR-KA",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1A1F2B", lt1: "FFFFFF", dk2: "3A465C", lt2: "EEF1F5",
    accent1: "C8102E", // pivot (red)
    accent2: "12808C", // direct (teal)
    accent3: "8A94A6", // neutral gray
    accent4: "E9A23B", // highlight amber
    accent5: "5B6B85", accent6: "C9D1DC", hlink: "12808C", folHlink: "5B6B85",
  },
};
fs.writeFileSync(path.join(__dirname, "theme.json"), JSON.stringify(THEME, null, 2));
const H = THEME.colors; // hex, for hex-only options (charts, backgrounds)

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.title = "Turkish <-> Georgian: direct or through English?";
pres.author = "stray";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "DARK",
  background: { color: H.dk1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.8, w: 9.0, h: 1.3, fontSize: 34, bold: true, color: C.background1, align: "left", valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: H.lt1 },
  margin: [0.3, 0.5, 0.5, 0.5],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.25, w: 9.0, h: 0.75, fontSize: 28, bold: true, color: C.text1, valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "stray · Turkish ↔ Georgian MT · FLORES-200 devtest, 1,012 sentences per direction", options: { x: 0.5, y: 5.22, w: 7.5, h: 0.25, fontSize: 9, color: C.accent5, margin: 0 } } },
  ],
  slideNumber: { x: 9.1, y: 5.22, w: 0.4, h: 0.25, fontSize: 9, color: H.accent5, align: "right" },
});

// ---------- shared styles ----------
const chartText = { fontFace: "+mn-lt" };
const axisStyle = (dark) => ({
  catAxisLabelColor: dark ? H.lt2 : H.dk2, valAxisLabelColor: dark ? H.accent6 : H.accent3,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 11, valAxisLabelFontSize: 9,
  dataLabelFontFace: "+mn-lt", dataLabelFontSize: 11, dataLabelColor: dark ? H.lt1 : H.dk1,
  titleFontFace: "+mn-lt", titleFontSize: 12, titleColor: dark ? H.lt1 : H.dk1,
  valGridLine: { color: dark ? "3A465C" : "E3E7ED", size: 0.5 }, catGridLine: { style: "none" },
  catAxisLineShow: true, valAxisLineShow: false,
});
const card = (slide, name, x, y, w, h, fillHex) =>
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { objectName: name, x, y, w, h, rectRadius: 0.08, fill: { color: fillHex }, line: { color: fillHex } });
const pill = (slide, name, x, y, label, color) => {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { objectName: name, x, y, w: 1.15, h: 0.26, rectRadius: 0.13, fill: { color }, line: { color } });
  slide.addText(label, { objectName: name + " text", x, y, w: 1.15, h: 0.26, fontSize: 10, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
};

// ================= 1. Title =================
{
  pres.addSection({ title: "Question" });
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Question" });
  s.addText("NLP Project 4 · group stray · İsmet Efe Balık", { objectName: "kicker", x: 0.5, y: 0.4, w: 5.0, h: 0.3, fontSize: 12, color: C.accent6, margin: 0, isTextBox: true });
  s.addText("Turkish ↔ Georgian:\ndirect, or through English?", { placeholder: "title" });

  // route diagram: TR -> KA (direct) and TR -> EN -> KA (pivot)
  const node = (name, x, y, label, color) => {
    s.addShape(pres.shapes.OVAL, { objectName: name, x, y, w: 0.62, h: 0.62, fill: { color }, line: { color } });
    s.addText(label, { objectName: name + " label", x, y, w: 0.62, h: 0.62, fontSize: 14, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
  };
  const arrow = (name, x, y, w, color) =>
    s.addShape(pres.shapes.LINE, { objectName: name, x, y, w, h: 0, line: { color, width: 2.5, endArrowType: "triangle" } });
  node("TR direct", 0.5, 2.6, "TR", H.dk2); arrow("direct arrow", 1.17, 2.91, 2.73, H.accent2); node("KA direct", 3.95, 2.6, "KA", H.dk2);
  s.addText("Direct · 1 pass", { objectName: "direct caption", x: 1.2, y: 2.57, w: 2.7, h: 0.3, fontSize: 12, bold: true, color: C.accent2, align: "center", margin: 0, isTextBox: true });
  node("TR pivot", 0.5, 3.45, "TR", H.dk2); arrow("pivot arrow 1", 1.17, 3.76, 1.0, H.accent1); node("EN pivot", 2.22, 3.45, "EN", H.accent5);
  arrow("pivot arrow 2", 2.89, 3.76, 1.01, H.accent1); node("KA pivot", 3.95, 3.45, "KA", H.dk2);
  s.addText("English pivot · 2 passes", { objectName: "pivot caption", x: 0.5, y: 4.12, w: 4.1, h: 0.3, fontSize: 12, bold: true, color: C.accent1, align: "center", margin: 0, isTextBox: true });

  s.addChart(pres.charts.BAR, [{ name: "Parallel sentences (millions)", labels: ["tr–en", "ka–en", "tr–ka"], values: [276.5, 16.1, 1.37] }], {
    objectName: "OPUS scarcity chart", x: 5.6, y: 2.2, w: 3.9, h: 2.25, barDir: "bar",
    showTitle: true, title: "Parallel sentences on OPUS (millions)", showLegend: false,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.##",
    chartColors: [H.accent3], valAxisHidden: true, valAxisMaxVal: 340, barGapWidthPct: 45,
    ...axisStyle(true), valGridLine: { style: "none" },
  });
  s.addText("tr–ka has 200× less parallel text than tr–en", { objectName: "scarcity note", x: 5.6, y: 4.45, w: 3.9, h: 0.3, fontSize: 11, italic: true, color: C.accent6, align: "center", margin: 0, isTextBox: true });
  s.addText("NLLB-200 (600M baseline, 3.3B) · FLORES-200 devtest, 1,012 sentences × 2 directions · beam 4 · test set frozen before any output", {
    objectName: "setup line", x: 0.5, y: 4.95, w: 9.0, h: 0.35, fontSize: 11, color: C.accent6, margin: 0, isTextBox: true });
  s.addNotes("Turkish and Georgian are neighbours, but almost no parallel text exists: 1.4 million OPUS pairs against 276 million for Turkish-English. So the question is: translate directly, or go through English? Same NLLB checkpoint for both routes, both directions, 1,012 frozen FLORES sentences.");
}

// ================= 2. Pseudo-Georgian =================
{
  pres.addSection({ title: "Findings" });
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Findings" });
  s.addText("The pivot writes Bulgarian in Georgian letters", { placeholder: "title" });

  const steps = [
    { k: "Turkish source", t: [{ text: "WiFi ile çalışan bir kapı zili yaptığını söyledi." }] },
    { k: "Pass 1 → English (correct)", t: [{ text: "He said he made a doorbell that worked with WiFi." }] },
    { k: "Pass 2 → “Georgian” (NLLB-600M)", t: "კაჱა, ფვ ნაოპაგთ ჟჲბჲნკა, კჲი ოპვრთგა ჟ Wi-Fi-ს.".split(/([ჱჲ])/).filter(Boolean)
        .map((p) => ({ text: p, options: /^[ჱჲ]$/.test(p) ? { color: C.accent1, bold: true } : {} })), geo: true },
    { k: "Read each letter back by alphabet position", t: [{ text: "каза, че направи … с Wi-Fi  =  Bulgarian “said that he made … with Wi-Fi”" }] },
  ];
  let y = 1.2;
  steps.forEach((st, i) => {
    const isBad = i >= 2;
    card(s, `step ${i + 1} card`, 0.5, y, 4.55, 0.86, isBad ? "FBE9EC" : H.lt2);
    s.addText(`${i + 1}  ${st.k}`, { objectName: `step ${i + 1} label`, x: 0.65, y: y + 0.07, w: 4.3, h: 0.25, fontSize: 11, bold: true, color: isBad ? C.accent1 : C.accent5, margin: 0, isTextBox: true });
    s.addText(st.t, { objectName: `step ${i + 1} text`, x: 0.65, y: y + 0.33, w: 4.3, h: 0.48, fontSize: 13, color: C.text1, margin: 0, valign: "top", isTextBox: true, ...(st.geo ? { fontFace: "Sylfaen" } : {}) });
    y += 0.98;
  });

  s.addChart(pres.charts.BAR, [{ name: "outputs", labels: ["600M direct", "600M pivot", "3.3B direct", "3.3B pivot", "3.3B pivot, human English", "3.3B pivot via Russian"], values: [0, 7, 0, 39, 34, 0] }], {
    objectName: "pseudo-Georgian chart", x: 5.3, y: 1.15, w: 4.25, h: 2.85, barDir: "bar",
    showTitle: true, title: "Hidden Bulgarian outputs, tr→ka (of 1,012)", showLegend: false,
    showValue: true, dataLabelPosition: "outEnd", catAxisOrientation: "maxMin", valAxisHidden: true, valAxisMaxVal: 46, barGapWidthPct: 40,
    chartColors: [H.accent2, H.accent1, H.accent2, H.accent1, H.accent1, H.accent3],
    ...axisStyle(false), catAxisLabelFontSize: 10, valGridLine: { style: "none" },
  });
  s.addText([
    { text: "A Unicode script check passes all of them; the archaic letters ", options: { bullet: { indent: 12 } } },
    { text: "ჱ ჲ", options: { fontFace: "Sylfaen", color: C.accent1, bold: true } },
    { text: " give it away.", options: { breakLine: true } },
    { text: "Human English into pass 2 still triggers it: the bug is in NLLB's English→Georgian step.", options: { bullet: { indent: 12 }, breakLine: true } },
    { text: "Subtitle scenes: 8 of 16 pivot outputs.", options: { bullet: { indent: 12 } } },
  ], { objectName: "pseudo-Georgian notes", x: 5.3, y: 4.05, w: 4.25, h: 1.05, fontSize: 11, color: C.text2, margin: 0, paraSpaceAfter: 3, valign: "top", isTextBox: true });
  s.addNotes("Our main finding. The pivot route sometimes does not write Georgian at all. NLLB writes Bulgarian and maps each Cyrillic letter to the Georgian letter at the same alphabet position. Every character is Georgian, so a script check passes it; archaic letters give it away. 7 sentences at 600M, 39 at 3.3B, zero on the direct route. Feeding the human English still triggers it, so the bug is in the English-to-Georgian step itself.");
}

// ================= 3. Scale flips the winner =================
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Findings" });
  s.addText("Which route wins depends on model size", { placeholder: "title" });
  s.addChart(pres.charts.BAR, [
    { name: "NLLB-600M", labels: ["tr→ka", "ka→tr"], values: [-1.35, -1.15] },
    { name: "NLLB-3.3B", labels: ["tr→ka", "ka→tr"], values: [0.97, -1.36] },
  ], {
    objectName: "route gap chart", x: 0.5, y: 1.15, w: 5.0, h: 3.55, barDir: "col",
    showTitle: true, title: "BLEU gap, direct − pivot (above 0 = direct better)",
    showLegend: true, legendPos: "b", legendFontFace: "+mn-lt", legendFontSize: 11, legendColor: H.dk2,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "+0.00;−0.00",
    valAxisMinVal: -2, valAxisMaxVal: 1.5, valAxisMajorUnit: 0.5, valAxisLabelFormatCode: "+0.0;−0.0;0",
    catAxisLabelPos: "low", chartColors: [H.accent3, H.dk1], barGapWidthPct: 60,
    ...axisStyle(false),
  });
  s.addText("All four gaps are significant: 95% article-clustered bootstrap CIs exclude 0.", { objectName: "gap caption", x: 0.5, y: 4.75, w: 5.0, h: 0.3, fontSize: 10, italic: true, color: C.accent5, margin: 0, isTextBox: true });

  const stats = [
    { big: "+2.32", unit: "BLEU", text: "tr→ka swing from 600M to 3.3B, 95% CI [+1.44, +3.24]: the winner flips", color: C.accent2 },
    { big: "−1.36", unit: "BLEU", text: "ka→tr at 3.3B: the pivot still wins (−1.15 at 600M)", color: C.accent1 },
    { big: "+0.96", unit: "BLEU", text: "our LoRA adapter (0.4% of weights) over 600M direct, tr→ka, trained on script-filtered OPUS", color: C.text1 },
  ];
  stats.forEach((st, i) => {
    const y = 1.2 + i * 1.18;
    card(s, `stat ${i + 1} card`, 5.85, y, 3.65, 1.02, H.lt2);
    s.addText([{ text: st.big, options: { fontSize: 26, bold: true, color: st.color } }, { text: " " + st.unit, options: { fontSize: 12, bold: true, color: C.accent5 } }],
      { objectName: `stat ${i + 1} number`, x: 6.0, y: y + 0.08, w: 3.4, h: 0.42, margin: 0, valign: "middle", isTextBox: true, fontFace: THEME.headFontFace });
    s.addText(st.text, { objectName: `stat ${i + 1} text`, x: 6.0, y: y + 0.5, w: 3.4, h: 0.46, fontSize: 11, color: C.text2, margin: 0, valign: "top", isTextBox: true });
  });
  s.addNotes("BLEU says the answer depends on model size. With the official 600M model the English pivot wins in both directions. With 3.3B, direct wins Turkish-to-Georgian; the swing is 2.3 BLEU and significant. Georgian-to-Turkish the pivot wins at both sizes. All intervals are article-clustered bootstrap. A small LoRA adapter on the frozen model adds about one BLEU over direct.");
}

// ================= 4. Judges =================
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Findings" });
  s.addText("The most consistent judge finds no winner", { placeholder: "title" });
  s.addChart(pres.charts.BAR, [
    { name: "tr→ka", labels: ["Gemini 3.8 Flash", "Jev 1.14", "Qwen3-32B", "Gemma-3-27B", "Phi-4"], values: [0.73, 0.60, 0.19, 0.09, 0.05] },
    { name: "ka→tr", labels: ["Gemini 3.8 Flash", "Jev 1.14", "Qwen3-32B", "Gemma-3-27B", "Phi-4"], values: [0.71, 0.54, -0.11, 0.08, 0.19] },
  ], {
    objectName: "swap kappa chart", x: 0.5, y: 1.15, w: 5.0, h: 3.55, barDir: "col",
    showTitle: true, title: "Swap consistency, Cohen's κ (200 items)",
    showLegend: true, legendPos: "b", legendFontFace: "+mn-lt", legendFontSize: 11, legendColor: H.dk2,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 9,
    valAxisMinVal: -0.2, valAxisMaxVal: 0.9, valAxisMajorUnit: 0.2, valAxisLabelFormatCode: "0.0",
    catAxisLabelPos: "low", chartColors: [H.dk1, H.accent3], barGapWidthPct: 50,
    ...axisStyle(false), catAxisLabelFontSize: 10,
  });
  const stats = [
    { big: "κ 0.48 / 0.67", text: "Gemini vs. my blind labels on items both decided (tr→ka / ka→tr); I read no Georgian", color: C.text1 },
    { big: "−0.07 [−0.16, +0.04]", text: "Gemini's net preference, direct − pivot, 600M tr→ka: no significant winner", color: C.text1 },
    { big: "12 vs 5 of 16", text: "subtitle scenes whose key fact survives, direct vs. pivot (Gemini check, p = 0.016), mostly the Bulgarian failure", color: C.accent2 },
  ];
  stats.forEach((st, i) => {
    const y = 1.2 + i * 1.18;
    card(s, `judge stat ${i + 1} card`, 5.85, y, 3.65, 1.02, H.lt2);
    s.addText(st.big, { objectName: `judge stat ${i + 1} number`, x: 6.0, y: y + 0.08, w: 3.4, h: 0.4, fontSize: 20, bold: true, color: st.color, margin: 0, valign: "middle", isTextBox: true, fontFace: THEME.headFontFace });
    s.addText(st.text, { objectName: `judge stat ${i + 1} text`, x: 6.0, y: y + 0.48, w: 3.4, h: 0.5, fontSize: 10.5, color: C.text2, margin: 0, valign: "top", isTextBox: true });
  });
  s.addNotes("Three-round judge: blind, fresh swap, then the reference. Gemini is the most consistent after the swap; Jev is close but sends about 80 percent of items to review; the open models are close to chance on Georgian. Gemini agrees with my blind labels at kappa 0.48 and 0.67 on items we both decided. And it finds no significant direct-versus-pivot winner, although BLEU does. On subtitles the direct route keeps the key fact far more often, mostly because of the Bulgarian failure.");
}

// ================= 5. Takeaways =================
{
  pres.addSection({ title: "Close" });
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Close" });
  s.addText("What to take away", { placeholder: "title" });
  const items = [
    "Check what language the output is, not the Unicode block: the pivot hides Bulgarian behind Georgian letters",
    "Report the route per model size: 600M and 3.3B pick different winners for tr→ka",
    "BLEU is the floor: the most consistent judge sees no winner where BLEU sees one",
  ];
  items.forEach((t, i) => {
    const y = 1.9 + i * 0.78;
    s.addShape(pres.shapes.OVAL, { objectName: `takeaway ${i + 1} badge`, x: 0.5, y, w: 0.5, h: 0.5, fill: { color: i === 0 ? H.accent1 : H.accent2 }, line: { color: i === 0 ? H.accent1 : H.accent2 } });
    s.addText(String(i + 1), { objectName: `takeaway ${i + 1} number`, x: 0.5, y, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
    s.addText(t, { objectName: `takeaway ${i + 1} text`, x: 1.2, y: y - 0.05, w: 5.2, h: 0.62, fontSize: 14, color: C.background1, margin: 0, valign: "middle", isTextBox: true });
  });
  s.addText("Also done", { objectName: "bonus heading", x: 6.9, y: 1.0, w: 2.6, h: 0.3, fontSize: 12, bold: true, color: C.accent6, margin: 0, isTextBox: true });
  ["Both directions", "LoRA + full fine-tune", "Jev next to Gemini", "4-judge council + κ", "Facts as a graph", "Subtitle reveals", "Cross-group test"].forEach((b, i) => {
    const y = 1.38 + i * 0.42;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { objectName: `bonus ${i + 1}`, x: 6.9, y, w: 2.6, h: 0.32, rectRadius: 0.16, fill: { color: H.dk2 }, line: { color: H.dk2 } });
    s.addText(b, { objectName: `bonus ${i + 1} text`, x: 6.9, y, w: 2.6, h: 0.32, fontSize: 11, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
  });
  s.addText("Code, runs, every number: github.com/Efeblk/mt-project4", { objectName: "repo link", x: 0.5, y: 4.85, w: 9.0, h: 0.35, fontSize: 13, color: C.accent6, margin: 0, isTextBox: true,
    hyperlink: { url: "https://github.com/Efeblk/mt-project4" } });
  s.addNotes("Three lessons: check what language the output really is; report the route per model size; and treat BLEU as the floor. All seven bonus tracks are in the repo with every run and number. Thank you.");
}

pres.writeFile({ fileName: OUT }).then((f) => console.log("wrote", f));
