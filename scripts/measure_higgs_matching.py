#!/usr/bin/env python3
"""Geometric H->bb daughter-to-reco-jet matching for ttHH NanoAODSIM.

Stage 1: ΔR<0.4, any reconstructed jet.
Stage 2: additionally pT>30, |eta|<2.4, selected-lepton cleaning ΔR>=0.4.
Stage 3: additionally Jet_btagUParTAK4B > 0.1272.

Truth daughter is the direct b/bbar of the last-copy Higgs; further b-copy
tracing and ancestry validation are separate studies.
"""
import argparse
import csv
import math
from pathlib import Path

import awkward as ak
import numpy as np
import uproot

BRANCHES = [
    'GenPart_pdgId', 'GenPart_genPartIdxMother', 'GenPart_statusFlags',
    'GenPart_pt', 'GenPart_eta', 'GenPart_phi',
    'Jet_pt', 'Jet_eta', 'Jet_phi', 'Jet_btagUParTAK4B',
    'Muon_pt', 'Muon_eta', 'Muon_phi', 'Muon_mediumId',
    'Muon_pfRelIso04_all',
    'Electron_pt', 'Electron_eta', 'Electron_phi', 'Electron_cutBased',
]
DR_CUT = 0.4
BTAG_WP = 0.1272
PT_BINS = [0, 20, 30, 50, 100, 200, float('inf')]
HPT_BINS = [0, 100, 200, 400, 800, float('inf')]
STAGES = ('geometric', 'selected', 'btagged')


def dphi(a, b):
    return np.arctan2(np.sin(a-b), np.cos(a-b))


def match_count(b_ids, eta, phi, jet_eta, jet_phi, keep):
    """Maximum number (0/1/2) of daughters matched to distinct jets."""
    selected_indices = np.flatnonzero(keep)
    if not len(selected_indices):
        return 0
    sets = []
    for b in b_ids:
        dr = np.hypot(jet_eta[selected_indices]-eta[b],
                      dphi(jet_phi[selected_indices], phi[b]))
        sets.append(set(selected_indices[dr < DR_CUT].tolist()))
    a, b = sets
    if a and b and len(a | b) >= 2:
        return 2
    return int(bool(a or b))


def last_higgs_bb(event):
    pdg = event['GenPart_pdgId']
    mothers = event['GenPart_genPartIdxMother']
    flags = event['GenPart_statusFlags']
    daughter_map = {}
    for i, m in enumerate(mothers):
        daughter_map.setdefault(m, []).append(i)
    pairs = []
    for h, code in enumerate(pdg):
        if code != 25 or not (int(flags[h]) & (1 << 13)):
            continue
        children = daughter_map.get(h, [])
        bs = [i for i in children if pdg[i] == 5]
        bbs = [i for i in children if pdg[i] == -5]
        if len(bs) == 1 and len(bbs) == 1:
            pairs.append((h, bs[0], bbs[0]))
    return pairs


def selected_leptons(ev):
    leptons = []
    for pt, eta, phi, medium, iso in zip(
        ev['Muon_pt'], ev['Muon_eta'], ev['Muon_phi'],
        ev['Muon_mediumId'], ev['Muon_pfRelIso04_all']
    ):
        if pt > 15 and abs(eta) < 2.4 and medium != 0 and iso < 0.25:
            leptons.append((eta, phi))
    for pt, eta, phi, cut in zip(
        ev['Electron_pt'], ev['Electron_eta'], ev['Electron_phi'],
        ev['Electron_cutBased']
    ):
        if pt > 15 and abs(eta) < 2.5 and cut >= 3:
            leptons.append((eta, phi))
    return leptons


def new_counter():
    return {'events': 0, 'hbb': 0, 'ambiguous_hbb': 0,
            **{f'{stage}_{n}': 0 for stage in STAGES for n in range(3)}}


def update_counter(stats, counts, hbb=True):
    stats['events'] += 1
    if hbb:
        stats['hbb'] += 1
        for stage, n in zip(STAGES, counts):
            stats[f'{stage}_{n}'] += 1


def write_summary(path, stats):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['stage', 'total_events', 'hbb_events', 'zero_matched',
                    'one_matched', 'both_matched', 'efficiency_per_hbb',
                    'efficiency_per_all'])
        for stage in STAGES:
            both = stats[f'{stage}_2']
            w.writerow([stage, stats['events'], stats['hbb'],
                        stats[f'{stage}_0'], stats[f'{stage}_1'], both,
                        both / stats['hbb'] if stats['hbb'] else '',
                        both / stats['events'] if stats['events'] else ''])


def find_bin(value, edges):
    return int(np.searchsorted(edges, value, side='right') - 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--filelist', default='config/filelists/ttHH.txt')
    parser.add_argument('--outdir', default='results/higgs_matching')
    parser.add_argument('--max-files', type=int, default=0,
                        help='0 means all files')
    parser.add_argument('--max-events', type=int, default=0,
                        help='0 means all events (across files)')
    parser.add_argument('--chunk-size', type=int, default=2000)
    args = parser.parse_args()
    files = [x.strip() for x in Path(args.filelist).read_text().splitlines()
             if x.strip() and not x.lstrip().startswith('#')]
    if args.max_files:
        files = files[:args.max_files]
    if not files:
        raise ValueError('File list is empty')
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stats = new_counter()
    bins = {axis: [new_counter() for _ in range(len(edges)-1)]
            for axis, edges in [('min_b_pt', PT_BINS), ('higgs_pt', HPT_BINS)]}

    for file_i, path in enumerate(files, start=1):
        with uproot.open(path) as root:
            tree = root['Events']
            missing = sorted(set(BRANCHES) - set(tree.keys()))
            if missing:
                raise RuntimeError(f'{path}: missing branches: {missing}')
            iterator = tree.iterate(BRANCHES, step_size=args.chunk_size, library='ak')
            for arr in iterator:
                # Convert one bounded chunk to plain Python event records.
                for ev in ak.to_list(arr):
                    stats['events'] += 1
                    candidates = last_higgs_bb(ev)
                    if len(candidates) > 1:
                        stats['ambiguous_hbb'] += 1
                    if len(candidates) != 1:
                        if args.max_events and stats['events'] >= args.max_events:
                            break
                        continue
                    stats['hbb'] += 1
                    h, b, bbar = candidates[0]
                    getas = np.asarray(ev['GenPart_eta'], dtype=float)
                    gphis = np.asarray(ev['GenPart_phi'], dtype=float)
                    jpt = np.asarray(ev['Jet_pt'], dtype=float)
                    jeta = np.asarray(ev['Jet_eta'], dtype=float)
                    jphi = np.asarray(ev['Jet_phi'], dtype=float)
                    jtag = np.asarray(ev['Jet_btagUParTAK4B'], dtype=float)
                    geometric = np.ones(len(jpt), dtype=bool)
                    selected = (jpt > 30) & (np.abs(jeta) < 2.4)
                    for leta, lphi in selected_leptons(ev):
                        selected &= np.hypot(jeta-leta, dphi(jphi, lphi)) >= 0.4
                    tagged = selected & (jtag > BTAG_WP)
                    counts = [match_count([b, bbar], getas, gphis,
                                          jeta, jphi, mask)
                              for mask in (geometric, selected, tagged)]
                    for stage, n in zip(STAGES, counts):
                        stats[f'{stage}_{n}'] += 1
                    values = {
                        'min_b_pt': min(ev['GenPart_pt'][b], ev['GenPart_pt'][bbar]),
                        'higgs_pt': ev['GenPart_pt'][h],
                    }
                    for axis, value in values.items():
                        edges = PT_BINS if axis == 'min_b_pt' else HPT_BINS
                        idx = find_bin(value, edges)
                        if 0 <= idx < len(bins[axis]):
                            item = bins[axis][idx]
                            item['hbb'] += 1
                            for stage, n in zip(STAGES, counts):
                                item[f'{stage}_{n}'] += 1
                    if args.max_events and stats['events'] >= args.max_events:
                        break
                if args.max_events and stats['events'] >= args.max_events:
                    break
        # Save a checkpoint after every file, including interrupted campaigns.
        write_summary(outdir / 'matching_summary.csv', stats)
        print(f'[{file_i}/{len(files)}] events={stats["events"]:,} '
              f'H->bb={stats["hbb"]:,} '
              f'both geometric={stats["geometric_2"]:,} '
              f'both selected={stats["selected_2"]:,} '
              f'both btagged={stats["btagged_2"]:,}', flush=True)
        if args.max_events and stats['events'] >= args.max_events:
            break

    with open(outdir / 'matching_by_pt.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['variable', 'bin_low', 'bin_high', 'stage',
                    'hbb_events', 'both_matched', 'efficiency'])
        for axis, items in bins.items():
            edges = PT_BINS if axis == 'min_b_pt' else HPT_BINS
            for i, item in enumerate(items):
                for stage in STAGES:
                    both = item[f'{stage}_2']
                    w.writerow([axis, edges[i], edges[i+1], stage,
                                item['hbb'], both,
                                both/item['hbb'] if item['hbb'] else ''])
    print('Results:', outdir / 'matching_summary.csv',
          'and', outdir / 'matching_by_pt.csv')
    print('Ambiguous direct H->bb candidate events:', stats['ambiguous_hbb'])

if __name__ == '__main__':
    main()
