from segconduite import decoupage


def _meta(n_vehicules=40, par_vehicule=10):
    meta = []
    for v in range(n_vehicules):
        for k in range(par_vehicule):
            meta.append(
                {
                    "index": len(meta),
                    "dongle": f"v{v}",
                    "trajet": f"v{v}_t{k % 3}",
                    "officiel": "validation" if k == 9 else "entrainement",
                }
            )
    return meta


def test_par_vehicule_sans_recouvrement():
    meta = _meta()
    d = decoupage.par_vehicule(meta)
    dongle = {m["index"]: m["dongle"] for m in meta}
    vus = {dongle[i] for i in d["entrainement"]}
    assert vus.isdisjoint({dongle[i] for i in d["test_inconnus"]})
    assert vus.isdisjoint({dongle[i] for i in d["validation"]})
    assert {dongle[i] for i in d["test_connus"]} <= vus
    tous = sorted(i for v in d.values() for i in v)
    assert tous == list(range(len(meta)))


def test_fuite_mesuree():
    meta = _meta()
    off = decoupage.officiel(meta)
    assert decoupage.fuite(meta, off)["part_vehicule_vu"] == 1.0
    veh = decoupage.par_vehicule(meta)
    assert decoupage.fuite(meta, veh, evaluation="test_inconnus")["part_vehicule_vu"] == 0.0
