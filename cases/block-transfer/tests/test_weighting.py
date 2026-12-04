import pandas as pd
import pytest

from block_transfer.core import weighting
from block_transfer.core.parameters import Parameters


def test_spec_4_formulas():
    # spec §4: gain=min(stock, r_receiver*H)*price; donor_loss=min(stock, r_donor*H)*price
    df = pd.DataFrame([
        # SA→SB OPT1 example: units 12, r_r 4, r_d 0.5, price 100
        dict(donor="SA", receiver="SB", option_id="OPT1", units=12,
             donor_rate=0.5, receiver_rate=4.0, list_price=100.0),
        # demand below stock: units 20, r_r 1 → gain 8*50
        dict(donor="X", receiver="Y", option_id="OPT9", units=20,
             donor_rate=0.0, receiver_rate=1.0, list_price=50.0),
    ])
    p = Parameters()  # H=8, unit cost 25
    result = weighting.weigh(df, p)
    assert result.iloc[0].gain == pytest.approx(1200.0)           # min(12,32)*100
    assert result.iloc[0].donor_loss == pytest.approx(400.0)      # min(12,4)*100
    assert result.iloc[0].transport_cost == pytest.approx(300.0)  # 25*12
    assert result.iloc[0].w == pytest.approx(500.0)
    assert result.iloc[1].gain == pytest.approx(400.0)            # min(20,8)*50
    assert result.iloc[1].donor_loss == pytest.approx(0.0)
    assert result.iloc[1].w == pytest.approx(400.0 - 0.0 - 500.0)  # transport 25*20


def test_weighting_margin_value():
    # value="margin": the value per unit is list price − cost price; transport cost the same
    df = pd.DataFrame([
        dict(donor="SA", receiver="SB", option_id="OPT1", units=12,
             donor_rate=0.5, receiver_rate=4.0, list_price=100.0, cost_price=40.0),
        dict(donor="X", receiver="Y", option_id="OPT9", units=20,
             donor_rate=0.0, receiver_rate=1.0, list_price=50.0, cost_price=20.0),
    ])
    p = Parameters()
    result = weighting.weigh(df, p, value="margin")
    assert result.iloc[0].gain == pytest.approx(720.0)            # min(12,32)*(100-40)
    assert result.iloc[0].donor_loss == pytest.approx(240.0)      # min(12,4)*60
    assert result.iloc[0].transport_cost == pytest.approx(300.0)  # 25*12, as with revenue
    assert result.iloc[0].w == pytest.approx(180.0)               # 720-240-300
    assert result.iloc[1].gain == pytest.approx(240.0)            # min(20,8)*30
    assert result.iloc[1].donor_loss == pytest.approx(0.0)
    assert result.iloc[1].w == pytest.approx(240.0 - 0.0 - 500.0)
    # the default "revenue" uses the list price even with a cost column present
    assert weighting.weigh(df, p).iloc[0].w == pytest.approx(500.0)


def test_weighting_unknown_value_is_an_error():
    df = pd.DataFrame([dict(units=1, donor_rate=0.0, receiver_rate=1.0, list_price=1.0,
                            cost_price=0.5)])
    with pytest.raises(ValueError):
        weighting.weigh(df, Parameters(), value="markup")
