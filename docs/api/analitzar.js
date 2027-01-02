// Boto "Analitzar ara": demana a GitHub que torni a buscar oportunitats.
// La clau (GH_TOKEN) nomes viu a Vercel, mai a la pagina.
const FLUX = "https://api.github.com/repos/guiilleeee/TradingBotPapin/actions/workflows/oportunitats.yml";

module.exports = async (req, res) => {
  res.setHeader("Access-Control-Allow-Origin", "https://guiilleeee.github.io");
  const fi = (codi, missatge) => res.status(codi).json({ missatge });
  if (req.method !== "POST") return fi(405, "Nomes des del boto.");
  const clau = process.env.GH_TOKEN;
  if (!clau) return fi(501, "El botó encara no està activat: falta la clau a Vercel.");
  const cap = {
    Authorization: `Bearer ${clau}`,
    Accept: "application/vnd.github+json",
    "User-Agent": "tradingbot-papin",
  };
  try {
    const r = await fetch(`${FLUX}/runs?per_page=1`, { headers: cap });
    if (!r.ok) return fi(502, "La clau no funciona. S’ha de revisar a Vercel.");
    const ult = (await r.json()).workflow_runs[0];
    if (ult && ult.status !== "completed") return fi(200, "Ja s’està analitzant. Uns minuts més.");
    // un intent cada 10 minuts, perque la pagina es publica
    if (ult && ult.conclusion === "success" && Date.now() - Date.parse(ult.created_at) < 600000)
      return fi(429, "S’acaba d’analitzar. Torna-ho a provar d’aquí a 10 minuts.");
    const d = await fetch(`${FLUX}/dispatches`, { method: "POST", headers: cap, body: JSON.stringify({ ref: "main" }) });
    if (!d.ok) return fi(502, "GitHub no ha acceptat l’ordre. S’ha de revisar la clau.");
    return fi(200, "Analitzant. Triga uns minuts; s’actualitzarà sol.");
  } catch (e) {
    return fi(502, "No s’ha pogut connectar amb GitHub.");
  }
};
