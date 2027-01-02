from avisos import revisar


def test_envia_una_sola_vegada_i_nomes_els_que_toquen():
    avisos = [
        {"id": "a", "ticker": "X", "preu": 10, "sentit": "sobre"},
        {"id": "b", "ticker": "X", "preu": 5, "sentit": "sota"},
    ]
    enviats, missatges = [], []
    enviats = revisar(avisos, enviats, lambda t: 11.0, missatges.append)
    enviats = revisar(avisos, enviats, lambda t: 11.0, missatges.append)
    assert enviats == ["a"]
    assert len(missatges) == 1


def test_un_preu_que_falla_no_atura_els_altres():
    def preu(ticker):
        if ticker == "MAL":
            raise RuntimeError
        return 1.0

    avisos = [
        {"id": "a", "ticker": "MAL", "preu": 2, "sentit": "sota"},
        {"id": "b", "ticker": "BE", "preu": 2, "sentit": "sota"},
    ]
    assert revisar(avisos, [], preu, lambda m: None) == ["b"]


def test_la_prova_s_envia_sense_mirar_preus():
    missatges = []
    avisos = [{"id": "p", "ticker": "PROVA", "preu": 0, "sentit": "prova"}]
    assert revisar(avisos, [], None, missatges.append) == ["p"]
    assert len(missatges) == 1
