"""utils/endpoint_semantics.py — rule-based semantic classifier for the 137
Open Finance dashboard endpoints (see reference/of_endpoint_catalog.csv).

Author: Pedro Feijo de Moraes

Maps an endpoint's Portuguese display label + its API family (`group` from
POST /api/endpoints) + phase into a semantic category and a credit-relevance
flag. Pure function, no I/O — unit-testable via ``python -m
utils.endpoint_semantics --self-test`` (run from Open_Finance_Debt/) or
``python Open_Finance_Debt/utils/endpoint_semantics.py --self-test``.

Categories
----------
    consent-mgmt     consent creation/renewal/extension/detail endpoints
    identity         cadastro: identificação/qualificação/relacionamento (PF+PJ)
    accounts         contas: balances, transactions, limits
    credit-browsing  credit-contract discovery: lists + contract identification
    credit-detail    credit-contract depth: parcelas, pagamentos, garantias
    cards            credit-card endpoints (limits, invoices, transactions)
    investments      fundos, renda fixa, tesouro, variable incomes, ANBIMA
    payments         payment-initiation endpoints (PIX, automatic payments)
    misc             câmbio, canais, credenciamento, resources, everything else

`credit_relevant` is True for credit-browsing, credit-detail, and cards — the
endpoint families that reveal borrower credit information to a receiver.
"""
from __future__ import annotations

import re
import unicodedata

SEMANTIC_CATEGORIES = ["consent-mgmt", "identity", "accounts", "credit-browsing",
                       "credit-detail", "cards", "investments", "payments", "misc"]

# Credit-operation API families (group names as served by /api/endpoints; matched
# accent-insensitively). Cards are handled as their own category below.
_CREDIT_GROUPS = ("emprestimo", "financiamento", "adiantamento a depositantes",
                  "direitos creditorios", "unarranged")


def _fold(s: str) -> str:
    """Lowercase + strip accents so rules survive label spelling variants."""
    s = unicodedata.normalize("NFKD", s or "")
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def classify_endpoint(label: str, api_group: str, phase: str) -> tuple[str, bool]:
    """(label, api_group, phase) -> (semantic_category, credit_relevant)."""
    lab, grp = _fold(label), _fold(api_group)

    # 1. consent management (owns 'Renovar consentimento' etc. before anything else)
    if "consent" in lab or "consent" in grp:
        return "consent-mgmt", False
    # 2. credit-operation families: depth vs browsing split on the sub-resource
    if any(g in grp for g in _CREDIT_GROUPS):
        if re.search(r"parcela|pagamento|garantia", lab):
            return "credit-detail", True
        return "credit-browsing", True
    # 3. credit cards
    if "cartao" in grp or "cartao" in lab or "credit-card" in grp:
        return "cards", True
    # 4. payment initiation (after credit groups so 'Pagamentos do Contrato' stays credit)
    if phase == "payment-initiation" or "pagamento" in grp or "pix" in lab:
        return "payments", False
    # 5. accounts (contas: saldos, transações, limites)
    if "conta" in grp or re.search(r"\bconta|transacoes|saldo|limite", lab):
        return "accounts", False
    # 6. identity / cadastro
    if "cadastr" in grp or re.search(r"identificacao|qualificacao|relacionamento|pessoa (natural|juridica)", lab):
        return "identity", False
    # 7. investments
    if re.search(r"invest|fundos|renda fixa|tesouro|titulos|variable|acoes", grp + " " + lab):
        return "investments", False
    # 8. everything else: câmbio, canais, credenciamento, resources, seguros…
    return "misc", False


# --------------------------------------------------------------------------- #
# Self-test — real labels observed in the live catalogs (2026-08-05)
# --------------------------------------------------------------------------- #
_FIXTURES: list[tuple[tuple[str, str, str], tuple[str, bool]]] = [
    (("Criar novo pedido de consentimento", "Consentimento", "transactional-data"), ("consent-mgmt", False)),
    (("Renovar consentimento", "Consentimento", "transactional-data"), ("consent-mgmt", False)),
    (("Obter detalhes de extensões feitas no consentimento", "Consentimento", "transactional-data"), ("consent-mgmt", False)),
    (("Empréstimos", "Empréstimos", "transactional-data"), ("credit-browsing", True)),
    (("Lista de financiamentos", "Financiamentos", "transactional-data"), ("credit-browsing", True)),
    (("Identificação do Contrato", "Empréstimos", "transactional-data"), ("credit-browsing", True)),
    (("Parcelas do Contrato", "Empréstimos", "transactional-data"), ("credit-detail", True)),
    (("Pagamentos do Contrato", "Financiamentos", "transactional-data"), ("credit-detail", True)),
    (("Garantias do Contrato", "Direitos Creditórios Descontados", "transactional-data"), ("credit-detail", True)),
    (("Adiantamento a Depositantes", "Adiantamento a Depositantes", "open-data"), ("credit-browsing", True)),
    (("Fatura do Cartão", "Cartão de Crédito", "transactional-data"), ("cards", True)),
    (("Lista de Contas", "Contas", "transactional-data"), ("accounts", False)),
    (("Transações da Conta", "Contas", "transactional-data"), ("accounts", False)),
    (("Identificação da Conta", "Contas", "transactional-data"), ("accounts", False)),
    (("Identificação pessoa natural", "Dados cadastrais", "transactional-data"), ("identity", False)),
    (("Qualificação pessoa natural", "Dados cadastrais", "transactional-data"), ("identity", False)),
    (("Relacionamento pessoa natural", "Dados cadastrais", "transactional-data"), ("identity", False)),
    (("Fundos de Investimento", "Fundos de Investimento", "transactional-data"), ("investments", False)),
    (("Criar pagamento", "Pagamentos", "payment-initiation"), ("payments", False)),
    (("Recorrências", "Pagamentos Automáticos", "payment-initiation"), ("payments", False)),
    (("Câmbio", "Câmbio", "open-data"), ("misc", False)),
    (("Recursos", "Resources", "transactional-data"), ("misc", False)),
    (("Canais de Atendimento", "Canais de Atendimento", "open-data"), ("misc", False)),
]


def self_test() -> int:
    bad = 0
    for (label, group, phase), expected in _FIXTURES:
        got = classify_endpoint(label, group, phase)
        if got != expected:
            print(f"FAIL {label!r} ({group}, {phase}): got {got}, expected {expected}")
            bad += 1
    used = {classify_endpoint(*args)[0] for args, _ in _FIXTURES}
    missing = [c for c in SEMANTIC_CATEGORIES if c not in used]
    if missing:
        print(f"FAIL fixture coverage: categories never produced: {missing}")
        bad += 1
    print(f"endpoint_semantics self-test: {len(_FIXTURES)} fixtures, {bad} failures")
    return 1 if bad else 0


if __name__ == "__main__":
    import sys
    if "--self-test" in sys.argv:
        raise SystemExit(self_test())
    print(__doc__)
