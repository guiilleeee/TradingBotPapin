// Avisos de preu i alta de notificacions des del tauler.
//  GH_TOKEN: escriu docs/avisos.json i demana a GitHub que desi el dispositiu.
//  AVIS_CODI: codi que posa la família, perque la pagina es publica.
// El servidor (avisos.py) mira els preus cada 15 minuts i envia la notificacio.
const crypto = require("crypto");
const REPO = "https://api.github.com/repos/guiilleeee/TradingBotPapin";
const FITXER = `${REPO}/contents/docs/avisos.json`;
const MAXIM = 30;

const iguals = (a, b) => {
  const h = (x) => crypto.createHash("sha256").update(String(x)).digest();
  return crypto.timingSafeEqual(h(a), h(b));
};

async function llegeix(cap) {
  const r = await fetch(`${FITXER}?ref=main`, { headers: cap, cache: "no-store" });
  if (r.status === 404) return { avisos: [] };
  if (!r.ok) throw new Error("github");
  const j = await r.json();
  return { sha: j.sha, avisos: JSON.parse(Buffer.from(j.content, "base64").toString("utf8")).avisos || [] };
}

async function desa(cap, avisos, sha) {
  const content = Buffer.from(JSON.stringify({ avisos }, null, 1)).toString("base64");
  const r = await fetch(FITXER, {
    method: "PUT",
    headers: cap,
    body: JSON.stringify({ message: "Avisos: canvi des del tauler [skip ci]", content, sha, branch: "main" }),
  });
  if (!r.ok) throw new Error("github");
}

module.exports = async (req, res) => {
  res.setHeader("Access-Control-Allow-Origin", "https://guiilleeee.github.io");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");
  if (req.method === "OPTIONS") return res.status(204).end();
  const fi = (codi, missatge, mes) => res.status(codi).json({ missatge, ...mes });
  const clau = (process.env.GH_TOKEN || "").trim();
  const codiBo = (process.env.AVIS_CODI || "").trim();
  if (!clau || !codiBo) return fi(501, "Els avisos encara no estan activats: falten dues claus a Vercel.");
  const cap = { Authorization: `Bearer ${clau}`, Accept: "application/vnd.github+json", "User-Agent": "tradingbot-papin" };
  try {
    if (req.method === "GET") return fi(200, "", { avisos: (await llegeix(cap)).avisos });
    const b = typeof req.body === "string" ? JSON.parse(req.body) : req.body || {};
    if (!iguals(b.codi || "", codiBo)) return fi(403, "El codi no és correcte.");

    if (b.accio === "subscriure") {
      const r = await fetch(`${REPO}/dispatches`, {
        method: "POST",
        headers: cap,
        body: JSON.stringify({ event_type: "push_subscribe", client_payload: b.dispositiu }),
      });
      return r.ok ? fi(200, "Notificacions activades. Tarden un parell de minuts.") : fi(502, "No s’ha pogut desar aquest dispositiu.");
    }

    const { sha, avisos } = await llegeix(cap);
    let nous;
    if (b.accio === "crear") {
      const preu = Number(b.preu);
      if (!/^[A-Z0-9.-]{1,12}$/.test(b.ticker || "") || !(preu > 0) || !["sobre", "sota"].includes(b.sentit))
        return fi(400, "Falta l’acció o el preu.");
      if (avisos.length >= MAXIM) return fi(400, `Ja n’hi ha ${MAXIM}. Esborra’n algun.`);
      nous = [...avisos, { id: crypto.randomUUID(), ticker: b.ticker, preu, sentit: b.sentit, creat: new Date().toISOString() }];
    } else if (b.accio === "prova") {
      // el servidor l'envia a la propera passada, sense mirar cap preu
      nous = [...avisos.filter((a) => a.sentit !== "prova"), { id: crypto.randomUUID(), ticker: "PROVA", preu: 0, sentit: "prova", creat: new Date().toISOString() }];
    } else if (b.accio === "esborrar") {
      nous = avisos.filter((a) => a.id !== b.id);
    } else return fi(400, "Ordre desconeguda.");
    await desa(cap, nous, sha);
    const fet = { crear: "Avís creat.", esborrar: "Avís esborrat.", prova: "Demanada. La del servidor arriba en menys de 15 minuts." };
    return fi(200, fet[b.accio], { avisos: nous });
  } catch (e) {
    return fi(502, "No s’ha pogut connectar amb GitHub. S’ha de revisar la clau.");
  }
};
