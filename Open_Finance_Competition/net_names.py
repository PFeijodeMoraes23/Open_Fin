"""net_names.py — one short display name per institution, for the PAPER's fragments and
figures (coding handoff Part R, Pedro 2026-11-22).

The dashboard's roster names are upper case and often carry the legal form
("PLUGGY BRASIL INSTITUICAO DE PAGAMENTO LTDA"), which the paper's tables used to
truncate with an ellipsis. `short(name)` returns the name the paper prints. The report
(NETWORK_OPFIN.md) keeps the roster names: callers apply `short` on the paper side only.

Keys are the roster name folded to ASCII upper case with collapsed spaces, so the map
does not depend on how a file encoded the accents. DISPLAY covers every institution
active in the transactional-data layer (91 on 2026-11-22). Anything else goes through
`_fallback` (legal forms stripped, title case, short acronyms kept) and is logged once,
so a new institution is visible rather than silently renamed.
"""
from __future__ import annotations

import logging
import re
import unicodedata

log = logging.getLogger(__name__)

DISPLAY: dict[str, str] = {
    "99PAY INSTITUICAO DE PAGAMENTO S.A.": "99Pay",
    "ACCREDITO": "Accredito",
    "ACESSO SOLUCOES": "Acesso Soluções",
    "AILOS": "Ailos",
    "AME DIGITAL BRASIL INSTITUICAO DE PAGAMENTO LTDA": "Ame Digital",
    "ASA SOCIEDADE DE CREDITO FINANCIAMENTO E INVESTIMENTO S.A.": "ASA",
    "ASAAS GESTAO FINANCEIRA": "Asaas",
    "BANCO AGIBANK": "Agibank",
    "BANCO ARBI": "Banco Arbi",
    "BANCO BMG": "BMG",
    "BANCO BOCOM BBM": "Bocom BBM",
    "BANCO BTG PACTUAL": "BTG Pactual",
    "BANCO C6": "C6 Bank",
    "BANCO CSF S/A": "Banco CSF",
    "BANCO DA AMAZONIA": "Banco da Amazônia",
    "BANCO DE LA NACION ARGENTINA": "Banco de la Nación Argentina",
    "BANCO DIGIMAIS": "Digimais",
    "BANCO DIGIO": "Digio",
    "BANCO DO BRASIL": "Banco do Brasil",
    "BANCO DO NORDESTE": "Banco do Nordeste",
    "BANCO GUANABARA": "Banco Guanabara",
    "BANCO INTER": "Inter",
    "BANCO MASTER S/A": "Banco Master",
    "BANCO MERCANTIL DO BRASIL": "Banco Mercantil",
    "BANCO ORIGINAL": "Banco Original",
    "BANCO PAN": "Banco Pan",
    "BANCO PAULISTA": "Banco Paulista",
    "BANCO RNX": "Banco RNX",
    "BANCO SAFRA": "Safra",
    "BANCO SOFISA": "Sofisa",
    "BANCO TOPAZIO": "Banco Topázio",
    "BANCO VOTORANTIM": "Banco Votorantim",
    "BANCO XP": "XP",
    "BANESTES": "Banestes",
    "BANRISUL": "Banrisul",
    "BELVO IP": "Belvo",
    "BNDES": "BNDES",
    "BPP": "BPP",
    "BRADESCO": "Bradesco",
    "BRB - BANCO DE BRASILIA": "BRB",
    "CAIXA ECONOMICA FEDERAL": "Caixa Econômica Federal",
    "CARTOS SCD": "Cartos",
    "CELCOIN": "Celcoin",
    "CIELO": "Cielo",
    "CITIBANK": "Citibank",
    "CLOUDWALK": "CloudWalk",
    "COOPFISCO": "Coopfisco",
    "COOPSEFES": "Coopsefes",
    "CRED SYSTEM SOCIEDADE DE CREDITO DIRETO SA": "Cred System",
    "CREFISA": "Crefisa",
    "CRYSTAL BMC": "Crystal BMC",
    "CUMBUCA INSTITUICAO DE PAGAMENTO LTDA": "Cumbuca",
    "DELEND INSTITUICAO DE PAGAMENTO LTDA": "Delend",
    "EFI BANK": "Efí Bank",
    "FINNET S/A - TECNOLOGIA E INSTITUICAO DE PAGAMENTO": "Finnet",
    "GERU": "Geru",
    "GOOGLE PAY BRASIL INSTITUICAO DE PAGAMENTO LTDA.": "Google Pay",
    "INFINIA BRASIL INSTITUICAO DE PAGAMENTO LTDA": "Infinia",
    "INICIADOR": "Iniciador",
    "ITAU UNIBANCO": "Itaú Unibanco",
    "KLAVI INSTITUICAO DE PAGAMENTO E GESTAO DE DADOS LTDA.": "Klavi",
    "LINA INSTITUICAO DE PAGAMENTO S.A": "Lina",
    "MERCADO PAGO": "Mercado Pago",
    "MIDWAY": "Midway",
    "NEON PAGAMENTOS": "Neon",
    "NUBANK": "Nubank",
    "OKTO": "Okto",
    "OPEN FINANCE BRASIL - FVP - INICIADOR": "Open Finance Brasil (FVP)",
    "PAGSEGURO": "PagSeguro",
    "PAGUEVELOZ": "PagueVeloz",
    "PARANA BANCO": "Paraná Banco",
    "PARATI CFI": "Parati",
    "PEFISA": "Pefisa",
    "PICPAY": "PicPay",
    "PLUGGY BRASIL INSTITUICAO DE PAGAMENTO LTDA": "Pluggy",
    "PORTOSEG": "Portoseg",
    "QI": "QI",
    "QUANTO NETWORK": "Quanto",
    "REALIZE CREDITO": "Realize Crédito",
    "REALIZE SOCIEDADE DE CREDITO, FINANCIAMENTO E INVESTIMENTO S.A.": "Realize CFI",
    "RECARGAPAY": "RecargaPay",
    "SANTANDER BRASIL": "Santander",
    "SHOPEE": "Shopee",
    "SICOOB": "Sicoob",
    "SICREDI": "Sicredi",
    "STONE": "Stone",
    "SOCINAL S.A. - CREDITO FINANCIAMENTO E INVESTIMENTO": "Socinal",
    "UNICRED DO BRASIL": "Unicred",
    "UNIPRIME CENTRAL": "Uniprime",
    "UP.P": "UP.P",
    "WILL IP": "Will Bank",
}
assert len(set(DISPLAY.values())) == len(DISPLAY), "two institutions share a display name"

_LEGAL = re.compile(
    r"\b(INSTITUICAO DE PAGAMENTO|SOCIEDADE DE CREDITO[ ,A-Z]*|S\.?/?A\.?|LTDA\.?|"
    r"SCFI|SCD|CFI|IP)\b.*$")
_SEEN_FALLBACK: set[str] = set()


def _key(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", s).strip().upper()


def _fallback(key: str) -> str:
    base = _LEGAL.sub("", key).strip(" -,.") or key
    words = [w if len(w) <= 3 and w.isalpha() and w not in {"DE", "DO", "DA", "E"}
             else w.capitalize() for w in base.split()]
    return " ".join(w.lower() if w in {"De", "Do", "Da", "E"} else w for w in words)


def short(name) -> str:
    """Paper display name for a roster name (see module docstring)."""
    if name is None or (isinstance(name, float) and name != name):
        return "—"
    k = _key(name)
    if k in DISPLAY:
        return DISPLAY[k]
    out = _fallback(k)
    if k not in _SEEN_FALLBACK:
        _SEEN_FALLBACK.add(k)
        log.info("net_names: no display name for %r — using %r", name, out)
    return out
