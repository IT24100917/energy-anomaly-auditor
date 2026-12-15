import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings('ignore')

import pytest  # noqa: E402


@pytest.fixture(scope='session')
def model():
    from energy_auditor.model import ModelBundle
    return ModelBundle.load(ROOT / 'model_bundle')


@pytest.fixture(scope='session')
def portfolio():
    from energy_auditor import demo
    return demo.demo_portfolio(days=300, seed=7)


@pytest.fixture(scope='session')
def portfolio_result(portfolio, model):
    from energy_auditor.audit import run_audit
    from energy_auditor.config import AuditConfig
    df, truth = portfolio
    return run_audit(df.to_csv(index=False).encode(), 'portfolio.csv', AuditConfig(), model), truth
