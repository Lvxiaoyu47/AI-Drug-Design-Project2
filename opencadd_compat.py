"""Compatibility support for the original TeachOpenCADD T008 alignment call.

Usage, after constructing the single-frame complexes::

    from opencadd_compat import prepare_opencadd
    prepare_opencadd(complexes)

Then keep the tutorial's original align(complexes, method=METHODS["mda"]).

The FASTA-to-selection function below is adapted from OpenCADD v1.0.1:
https://github.com/volkamerlab/opencadd/blob/v1.0.1/opencadd/structure/superposition/sequences.py

Its residue/segment mapping and selection construction are retained. Changes
are limited to replacing removed Biopython alphabet APIs with modern AlignIO
reading and the same default FASTA gap character, "-".

MIT License

Copyright (c) 2020 Volkamer Lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import numpy as np
from Bio import AlignIO

__all__ = ["prepare_opencadd"]


def _fasta2select(
    fastafilename,
    ref_resids=None,
    ref_segids=None,
    target_resids=None,
    target_segids=None,
    backbone_selection="backbone or name CB",
):
    """Return selection strings that will select equivalent residues.

    The function takes two pre-aligned sequences in a FASTA file and
    constructs MDAnalysis selection strings of the common atoms. When
    these two strings are applied to the two different proteins they
    will generate AtomGroups of the aligned residues.


    Parameters
    ----------
    fastafilename : str, path to filename
        FASTA file with first sequence as reference and
        second the one to be aligned (ORDER IS IMPORTANT!)
    ref_resids : list (optional)
        sequence of resids as they appear in the reference structure
    target_resids : list (optional)
        sequence of resids as they appear in the target
    ref_segids : list (optional)
        sequence of segids as they appear in the reference structure
    target_segids : list (optional)
        sequence of segids as they appear in the target
    Returns
    -------
    dict
        dictionary with 'reference' and 'mobile' selection string

    """
    with open(fastafilename) as fasta:
        alignment = AlignIO.read(fasta, "fasta")

    nseq = len(alignment)
    if nseq != 2:
        raise ValueError("Only two sequences in the alignment can be processed.")

    orig_resids = [ref_resids, target_resids]
    orig_segids = [np.asarray(ref_segids), np.asarray(target_segids)]
    for iseq, a in enumerate(alignment):
        # need iseq index to change orig_resids
        if orig_resids[iseq] is None:
            # build default: assume consecutive numbering of all
            # residues in the alignment
            GAP = "-"
            length = len(a.seq) - a.seq.count(GAP)
            orig_resids[iseq] = np.arange(1, length + 1)
        else:
            orig_resids[iseq] = np.asarray(orig_resids[iseq])
        # repeat for segment ids
        if orig_segids[iseq] is None:
            # build default: assume consecutive numbering of all
            # residues in the alignment
            GAP = "-"
            length = len(a.seq) - a.seq.count(GAP)
            orig_segids[iseq] = np.full(length, "")
        else:
            orig_segids[iseq] = np.asarray(orig_segids[iseq])
    seq2resids = list(zip(orig_resids, orig_segids))

    def resid_factory(alignment, seq2resids):
        """Return a function that gives the resid for a position ipos in
        the nseq'th alignment.

        resid = resid_factory(alignment,seq2resids)
        r = resid(nseq,ipos)

        It is based on a look up table that translates position in the
        alignment to the residue number in the original
        sequence/structure.

        The first index of resid() is the alignmment number, the
        second the position in the alignment.

        seq2resids translates the residues in the sequence to resid
        numbers in the psf. In the simplest case this is a linear map
        but if whole parts such as loops are ommitted from the protein
        the seq2resids may have big gaps.

        Format: a tuple of two numpy arrays; the first array is for
        the reference, the second for the target, The index in each
        array gives the consecutive number of the amino acid in the
        sequence, the value the resid in the structure/psf.

        Note: assumes that alignments have same length and are padded if
        necessary.
        """
        # could maybe use Bio.PDB.StructureAlignment instead?
        nseq = len(alignment)
        t = np.zeros((nseq, alignment.get_alignment_length()), dtype=int)
        s = np.zeros((nseq, alignment.get_alignment_length()), dtype=object)
        for iseq, a in enumerate(alignment):
            GAP = "-"
            indices = np.cumsum(np.where(np.array(list(a.seq)) == GAP, 0, 1)) - 1
            t[iseq, :] = seq2resids[iseq][0][indices]
            s[iseq, :] = seq2resids[iseq][1][indices]
            # -1 because seq2resid is index-1 based (resids start at 1)

        def resid(nseq, ipos, t=t, s=s):
            return t[nseq, ipos], s[nseq, ipos]

        return resid

    resid = resid_factory(alignment, seq2resids)
    res_list = []  # collect individual selection string

    # should be the same for both seqs
    GAP = "-"
    if GAP != "-":
        raise ValueError("Different gap characters in sequence 'target' and 'mobile'.")
    for ipos in range(alignment.get_alignment_length()):
        aligned = list(alignment[:, ipos])
        if GAP in aligned:
            continue  # skip residue if it's not matching any
        template = "( resid {:d} and segid {:s}" + f" and ( {backbone_selection} ) )"
        res_list.append([template.format(*resid(iseq, ipos)) for iseq in range(nseq)])

    sel = np.array(res_list).transpose()

    ref_selection = " or ".join(sel[0])
    target_selection = " or ".join(sel[1])
    return {"reference": ref_selection, "mobile": target_selection}


def prepare_opencadd(complexes):
    """Prepare T008 single-frame PDB complexes for the original OpenCADD API.

    This updates only the current Python process. Run it after creating
    complexes and again after restarting the notebook kernel.
    """
    from MDAnalysis.topology.MMTFParser import Models
    from opencadd.structure.superposition import sequences
    from opencadd.structure.superposition.engines import mda

    complexes = list(complexes)
    for structure in complexes:
        if len(structure.trajectory) != 1:
            raise ValueError(
                "This T008 compatibility helper supports single-frame structures."
            )
        if not hasattr(structure._topology, "models"):
            structure.add_TopologyAttr(
                Models(np.zeros(len(structure.segments), dtype=int))
            )

    sequences.fasta2select = _fasta2select
    mda.fasta2select = _fasta2select

