from src.reactor_model import simulate, validate, report

def test_balances():
    v,s=simulate()
    validate(s)
    assert abs(report(s).iloc[0].conversion_pct-19.0985)<0.001
