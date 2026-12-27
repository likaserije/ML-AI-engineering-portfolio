import pytest
from fpdf import FPDF

from src.ingest import build_index
from src.rag import RagPipeline
from src.store import VectorStore
from tests.fakes import HashEmbedder, StubLLM

ALPHA = [
    "Risk governance requires accountable leadership. Organizations should establish governance "
    "structures and assign clear roles for risk oversight across the lifecycle of AI systems.",
    "Measurement of model performance involves benchmarks, test sets and metrics. Evaluation "
    "should be repeated whenever the data or the model changes.",
]
BETA = [
    "Confabulation occurs when generative systems produce confident but false statements. "
    "Mitigations include grounding outputs in trusted documents and human review.",
    "Data privacy risks arise when training data contains personal information. Teams should "
    "minimize collection and apply strict access controls.",
]


def _make_pdf(path, pages):
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for text in pages:
        pdf.add_page()
        pdf.multi_cell(0, 8, text)
    pdf.output(str(path))


@pytest.fixture(scope="session")
def docs_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("docs")
    _make_pdf(d / "alpha-guide.pdf", ALPHA)
    _make_pdf(d / "beta-profile.pdf", BETA)
    return d


@pytest.fixture(scope="session")
def index_dir(tmp_path_factory, docs_dir):
    out = tmp_path_factory.mktemp("index")
    build_index(docs_dir, out, HashEmbedder(), chunk_size=400, overlap=50, progress=lambda *_: None)
    return out


@pytest.fixture()
def make_pipeline(index_dir):
    def _make(llm=None, min_similarity=0.0, top_k=3):
        return RagPipeline(HashEmbedder(), llm or StubLLM(), VectorStore.load(index_dir),
                           top_k=top_k, min_similarity=min_similarity)
    return _make
