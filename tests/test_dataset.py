import warnings

import pandas as pd
import pytest
import torch
from grelu.sequence.format import strings_to_one_hot

from decima.constants import DECIMA_CONTEXT_SIZE
from decima.data.dataset import GeneDataset, SeqDataset, VariantDataset, _check_genome_build


def test_gene_dataset():
    ds = GeneDataset()
    assert len(ds) == 18457
    assert ds[0].shape == (5, DECIMA_CONTEXT_SIZE)

    ds = GeneDataset(genes=[
        "SPI1", "GATA1", "ARMC5", "CD68", "FOXN3", "SOX3", "COL11A2", "JUN", "UBXN2A", "COX5B"
    ])
    assert len(ds) == 10
    assert ds[0].shape == (5, DECIMA_CONTEXT_SIZE)

    ds = GeneDataset(max_seq_shift=100)
    assert len(ds) == 18457

    ds = GeneDataset(max_seq_shift=100, augment_mode="serial")
    assert len(ds) == 18457 * 201


def test_SeqDataset():
    dataset = SeqDataset(
        seqs=["A" * DECIMA_CONTEXT_SIZE, "T" * DECIMA_CONTEXT_SIZE, "C" * DECIMA_CONTEXT_SIZE],
        gene_mask_starts=[1, 1, 1],
        gene_mask_ends=[2, 2, 2],
    )
    assert len(dataset) == 3
    assert dataset[0].shape == (5, DECIMA_CONTEXT_SIZE)
    assert dataset[1].shape == (5, DECIMA_CONTEXT_SIZE)

    df = pd.DataFrame(
        {
            "seq": ["A" * DECIMA_CONTEXT_SIZE, "T" * DECIMA_CONTEXT_SIZE, "C" * DECIMA_CONTEXT_SIZE],
            "gene_mask_start": [1, 1, 1],
            "gene_mask_end": [2, 2, 2],
        }
    )
    dataset = SeqDataset.from_dataframe(df)
    assert len(dataset) == 3
    assert dataset[0].shape == (5, DECIMA_CONTEXT_SIZE)

    dataset = SeqDataset.from_fasta("tests/data/seqs.fasta")
    assert len(dataset) == 2
    assert dataset[0].shape == (5, DECIMA_CONTEXT_SIZE)

    one_hot = torch.cat([
        strings_to_one_hot(["A" * DECIMA_CONTEXT_SIZE, "T" * DECIMA_CONTEXT_SIZE]),
        torch.ones(2, 1, DECIMA_CONTEXT_SIZE),
    ], dim=1)
    dataset = SeqDataset.from_one_hot(one_hot)
    assert len(dataset) == 2
    assert dataset[0].shape == (5, DECIMA_CONTEXT_SIZE)
    assert dataset.gene_mask_starts == [0, 0]
    assert dataset.gene_mask_ends == [524287, 524287]


def test_check_genome_build_hg38(recwarn):
    assert _check_genome_build("hg38", reference_cache=True) is True
    assert _check_genome_build("hg38", reference_cache=False) is False
    assert len(recwarn) == 0


def test_check_genome_build_other_assembly():
    # Gene coordinates are hg38, so another assembly name warns and disables the hg38 reference cache
    with pytest.warns(UserWarning, match="not hg38"):
        assert _check_genome_build("hg19", reference_cache=True) is False


def test_check_genome_build_fasta_path(tmp_path):
    # A FASTA file may be hg38, so it only warns and keeps the requested cache setting
    fasta = tmp_path / "genome.fa"
    fasta.write_text(">chr1\nACGT\n")
    with pytest.warns(UserWarning, match="only valid if this FASTA is hg38"):
        assert _check_genome_build(str(fasta), reference_cache=True) is True
    with pytest.warns(UserWarning):
        assert _check_genome_build(str(fasta), reference_cache=False) is False


def test_variant_dataset_checks_genome_build(monkeypatch):
    # Stop right after the genome check so the test does not need the Decima metadata
    def stop(*args, **kwargs):
        raise RuntimeError("metadata loaded")

    monkeypatch.setattr("decima.data.dataset.DecimaResult.load", stop)
    variants = pd.DataFrame({"chrom": ["chr1"], "pos": [1000018], "ref": ["G"], "alt": ["A"]})

    with pytest.warns(UserWarning, match="not hg38"), pytest.raises(RuntimeError, match="metadata loaded"):
        VariantDataset(variants, genome="hg19")

    # Custom metadata may have coordinates for another assembly, so no warning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeError, match="metadata loaded"):
            VariantDataset(variants, metadata_anndata="custom.h5ad", genome="hg19")
