"""Parser for GasLib network (.net) and nomination (.scn) files.

Reference: Schmidt et al. (2017) GasLib - A Library of Gas Network Instances,
Data 2(4):40, doi:10.3390/data2040040.
"""
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

NS = {'g': 'http://gaslib.zib.de/Gas', 'f': 'http://gaslib.zib.de/Framework'}


def _val(el, tag, default=None):
    c = el.find('g:' + tag, NS)
    return float(c.get('value')) if c is not None else default


@dataclass
class Network:
    name: str
    nodes: dict = field(default_factory=dict)   # id -> dict
    arcs: list = field(default_factory=list)    # list of dict
    gas: dict = field(default_factory=dict)     # natural-gas properties


def read_net(path):
    root = ET.parse(path).getroot()
    title = root.find('f:information/f:title', NS).text
    net = Network(name=title)
    for el in root.find('f:nodes', NS):
        kind = el.tag.split('}')[1]
        nid = el.get('id')
        d = dict(kind=kind, x=float(el.get('x')), y=float(el.get('y')),
                 lon=float(el.get('geoWGS84Long')) if el.get('geoWGS84Long') else None,
                 lat=float(el.get('geoWGS84Lat')) if el.get('geoWGS84Lat') else None,
                 height=_val(el, 'height', 0.0),
                 pmin=_val(el, 'pressureMin'), pmax=_val(el, 'pressureMax'),
                 flowmax=_val(el, 'flowMax'))
        if kind == 'source' and not net.gas:
            net.gas = dict(T=_val(el, 'gasTemperature'),
                           cal=_val(el, 'calorificValue'),       # MJ / Nm3
                           rho_n=_val(el, 'normDensity'),        # kg / Nm3
                           M=_val(el, 'molarMass'),              # kg / kmol
                           pc=_val(el, 'pseudocriticalPressure'),
                           Tc=_val(el, 'pseudocriticalTemperature'))
        net.nodes[nid] = d
    for el in root.find('f:connections', NS):
        kind = el.tag.split('}')[1]
        a = dict(kind=kind, id=el.get('id'), u=el.get('from'), v=el.get('to'))
        if kind == 'pipe':
            a.update(L=_val(el, 'length') * 1e3,               # m
                     D=_val(el, 'diameter') / 1e3,             # m
                     eps=_val(el, 'roughness'),                # m
                     U=_val(el, 'heatTransferCoefficient', 2.0))  # W/m2K
        elif kind == 'compressorStation':
            a.update(pin_min=_val(el, 'pressureInMin'),
                     pout_max=_val(el, 'pressureOutMax'))
        elif kind == 'controlValve':
            a.update(dp_min=_val(el, 'pressureDifferentialMin'),
                     dp_max=_val(el, 'pressureDifferentialMax'))
        net.arcs.append(a)
    return net


def read_scn(path):
    """Return {node_id: signed flow in 1000 Nm3/h} (+ entry, - exit)."""
    root = ET.parse(path).getroot()
    out = {}
    for el in root.iter('{http://gaslib.zib.de/Gas}node'):
        f = el.find('g:flow', NS)
        if f is None:
            continue
        q = float(f.get('value'))
        out[el.get('id')] = q if el.get('type') == 'entry' else -q
    return out
