// Boto "Analitzar ara":
//  - GH_TOKEN: demana a GitHub que torni a calcular preus i oportunitats.
//  - ROUTINE_URL + ROUTINE_TOKEN: engega la tasca de Claude Code que mira les noticies.
// Les claus nomes viuen a Vercel, mai a la pagina.
const FLUX = "https://api.github.com/repos/guiilleeee/TradingBotPapin/actions/workflows/oportunitats.yml";
const NOTICIES = "https://raw.githubusercontent.com/guiilleeee/TradingBotPapin/main/docs/noticies.json";
const HORES = 6;
let ultimaEngegada = 0;

async function preus(clau) {
  const cap = { Authorization: `Bearer ${clau}`, Accept: "application/vnd.github+json", "User-Agent": "tradingbot-papin" };
  const r = await fetch(`${FLUX}/runs?per_page=1`, { headers: cap });
  if (!r.ok) return [502, "La clau de GitHub no funciona. S’ha de revisar a Vercel."];
  const ult = (await r.json()).workflow_runs[0];
  if (ult && ult.status !== "completed") return [200, "Ja s’està analitzant. Uns minuts més."];
  // un intent cada 10 minuts, perque la pagina es publica
  if (ult && ult.conclusion === "success" && Date.now() - Date.parse(ult.created_at) < 600000)
    return [429, "S’acaba d’analitzar. Torna-ho a provar d’aquí a 10 minuts."];
  const d = await fetch(`${FLUX}/dispatches`, { method: "POST", headers: cap, body: JSON.stringify({ ref: "main" }) });
  if (!d.ok) return [502, "GitHub no ha acceptat l’ordre. S’ha de revisar la clau."];
  return [200, "Analitzant. Triga uns minuts; s’actualitzarà sol."];
}

async function claude(url, clau) {
  const massa = [429, `Claude ja ho ha mirat fa poc. Es pot tornar a demanar cada ${HORES} hores.`];
  if (Date.now() - ultimaEngegada < HORES * 3600000) return massa;
  const n = await fetch(`${NOTICIES}?t=${Date.now()}`).then((r) => (r.ok ? r.json() : {})).catch(() => ({}));
  if (n.generat && Date.now() - Date.parse(n.generat) < HORES * 3600000) return massa;
  ultimaEngegada = Date.now();
  const r = await fetch(url, {
    method: "POST",
    headers: { Authorization: `Bearer ${clau}`, "anthropic-version": "2026-10-21", "Content-Type": "application/json" },
    body: JSON.stringify({ text: "Botó Analitzar ara del tauler." }),
  });
  if (!r.ok) {
    ultimaEngegada = 0;
    return [502, "Claude no ha acceptat l’ordre. S’ha de revisar l’adreça i la clau a Vercel."];
  }
  return [200, "Claude hi treballa. Triga uns 10-15 minuts."];
}

module.exports = async (req, res) => {
  res.setHeader("Access-Control-Allow-Origin", "https://guiilleeee.github.io");
  const fi = (codi, missatge, mes) => res.status(codi).json({ missatge, ...mes });
  if (req.method !== "POST") return fi(405, "Nomes des del boto.");
  const { GH_TOKEN, ROUTINE_URL, ROUTINE_TOKEN } = process.env;
  const url = (ROUTINE_URL || "").trim();
  const clauRutina = (ROUTINE_TOKEN || "").trim();
  const rutina = url && clauRutina;
  if (!GH_TOKEN && !rutina) return fi(501, "El botó encara no està activat: falta la clau a Vercel.");
  // nomes s'envia la clau a l'adreca d'Anthropic; els valors no es mostren mai
  if (rutina && !/^https:\/\/api\.anthropic\.com\/v1\/claude_code\/routines\/[\w-]+\/fire$/.test(url))
    return fi(502, "ROUTINE_URL no és correcta: ha de ser l’adreça sencera de la tasca, acabada en /fire.");
  if (rutina && !/^sk-ant-[\w-]+$/.test(clauRutina))
    return fi(502, "ROUTINE_TOKEN no és correcta: ha de ser només el token, que comença per sk-ant-.");
  try {
    const p = GH_TOKEN ? await preus(GH_TOKEN) : null;
    if (!rutina) return fi(...p);
    const c = await claude(url, clauRutina);
    if (c[0] === 200) return fi(200, c[1], { claude: true });
    // Claude no, pero els preus si que s'han demanat
    if (p && p[0] === 200) return fi(...p);
    return fi(...c);
  } catch (e) {
    ultimaEngegada = 0;
    return fi(502, "No s’ha pogut connectar.");
  }
};
