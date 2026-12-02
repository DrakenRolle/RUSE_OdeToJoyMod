"""Which country goes to which sector (design decision, 2026-11-07: the sectors where ruse cards act are the larger
countries of Europe; the small ones are merged into regions of their own, not handed to a neighbour).

Keys are Natural Earth's ADM0_A3 codes (ne_10m_admin_0_countries). A country of the frame missing here gets the
sector of the nearest listed country (said by the generator). Each sector's `name` is its label in the game's
languages (us, fr, ger, ita, spa, pol, ru, cz, jpn, sc: those left out fall back to `us`).
"""
from __future__ import annotations

# sector id -> (names, member countries). Order = sector numbers in the scenario (0 up).
SECTORS: list[tuple[str, dict, tuple[str, ...]]] = [
    # --- big countries: a sector each ------------------------------------------------------------------------
    ("ESP", {"us": "Spain", "ger": "Spanien", "fr": "Espagne", "ita": "Spagna", "spa": "España", "pol": "Hiszpania"},
     ("ESP", "AND", "GIB")),
    ("PRT", {"us": "Portugal", "ger": "Portugal", "fr": "Portugal", "ita": "Portogallo", "spa": "Portugal"},
     ("PRT",)),
    ("FRA", {"us": "France", "ger": "Frankreich", "fr": "France", "ita": "Francia", "spa": "Francia", "pol": "Francja"},
     ("FRA", "MCO")),
    ("GBR", {"us": "United Kingdom", "ger": "Großbritannien", "fr": "Royaume-Uni", "ita": "Regno Unito",
             "spa": "Reino Unido", "pol": "Wielka Brytania"},
     ("GBR", "IMN", "GGY", "JEY")),
    ("IRL", {"us": "Ireland", "ger": "Irland", "fr": "Irlande", "ita": "Irlanda", "spa": "Irlanda", "pol": "Irlandia"},
     ("IRL",)),
    ("DEU", {"us": "Germany", "ger": "Deutschland", "fr": "Allemagne", "ita": "Germania", "spa": "Alemania",
             "pol": "Niemcy"},
     ("DEU",)),
    ("ITA", {"us": "Italy", "ger": "Italien", "fr": "Italie", "ita": "Italia", "spa": "Italia", "pol": "Włochy"},
     ("ITA", "SMR", "VAT", "MLT")),
    ("POL", {"us": "Poland", "ger": "Polen", "fr": "Pologne", "ita": "Polonia", "spa": "Polonia", "pol": "Polska"},
     ("POL",)),
    ("NOR", {"us": "Norway", "ger": "Norwegen", "fr": "Norvège", "ita": "Norvegia", "spa": "Noruega",
             "pol": "Norwegia"},
     ("NOR",)),
    ("SWE", {"us": "Sweden", "ger": "Schweden", "fr": "Suède", "ita": "Svezia", "spa": "Suecia", "pol": "Szwecja"},
     ("SWE",)),
    ("FIN", {"us": "Finland", "ger": "Finnland", "fr": "Finlande", "ita": "Finlandia", "spa": "Finlandia",
             "pol": "Finlandia"},
     ("FIN", "ALD")),
    ("UKR", {"us": "Ukraine", "ger": "Ukraine", "fr": "Ukraine", "ita": "Ucraina", "spa": "Ucrania", "pol": "Ukraina"},
     ("UKR",)),
    ("BLR", {"us": "Belarus", "ger": "Belarus", "fr": "Biélorussie", "ita": "Bielorussia", "spa": "Bielorrusia",
             "pol": "Białoruś"},
     ("BLR",)),
    ("RUS", {"us": "Russia", "ger": "Russland", "fr": "Russie", "ita": "Russia", "spa": "Rusia", "pol": "Rosja"},
     ("RUS",)),
    ("ROU", {"us": "Romania", "ger": "Rumänien", "fr": "Roumanie", "ita": "Romania", "spa": "Rumania",
             "pol": "Rumunia"},
     ("ROU",)),
    ("BGR", {"us": "Bulgaria", "ger": "Bulgarien", "fr": "Bulgarie", "ita": "Bulgaria", "spa": "Bulgaria",
             "pol": "Bułgaria"},
     ("BGR",)),
    ("GRC", {"us": "Greece", "ger": "Griechenland", "fr": "Grèce", "ita": "Grecia", "spa": "Grecia", "pol": "Grecja"},
     ("GRC",)),
    ("TUR", {"us": "Turkey", "ger": "Türkei", "fr": "Turquie", "ita": "Turchia", "spa": "Turquía", "pol": "Turcja"},
     ("TUR",)),
    # --- small countries merged into regions -------------------------------------------------------------------
    ("BENELUX", {"us": "Benelux", "ger": "Benelux", "fr": "Benelux", "ita": "Benelux", "spa": "Benelux"},
     ("BEL", "NLD", "LUX")),
    ("ALPS", {"us": "Alpine States", "ger": "Alpenländer", "fr": "Pays alpins", "ita": "Paesi alpini",
              "spa": "Países alpinos", "pol": "Kraje alpejskie"},
     ("AUT", "CHE", "LIE")),
    ("CENTRAL", {"us": "Central Europe", "ger": "Mitteleuropa", "fr": "Europe centrale", "ita": "Europa centrale",
                 "spa": "Europa Central", "pol": "Europa Środkowa"},
     ("CZE", "SVK", "HUN")),
    ("NORDIC_S", {"us": "Denmark", "ger": "Dänemark", "fr": "Danemark", "ita": "Danimarca", "spa": "Dinamarca",
                  "pol": "Dania"},
     ("DNK", "FRO")),
    ("BALTIC", {"us": "Baltic States", "ger": "Baltikum", "fr": "Pays baltes", "ita": "Paesi baltici",
                "spa": "Países bálticos", "pol": "Kraje bałtyckie"},
     ("EST", "LVA", "LTU")),
    ("WBALKAN", {"us": "Western Balkans", "ger": "Westbalkan", "fr": "Balkans occidentaux", "ita": "Balcani occidentali",
                 "spa": "Balcanes occidentales", "pol": "Bałkany Zachodnie"},
     ("SVN", "HRV", "BIH", "SRB", "MNE", "KOS", "MKD", "ALB")),
    ("MOLDOVA", {"us": "Moldova", "ger": "Moldau", "fr": "Moldavie", "ita": "Moldavia", "spa": "Moldavia",
                 "pol": "Mołdawia"},
     ("MDA",)),
    ("LEVANT", {"us": "Levant", "ger": "Levante", "fr": "Levant", "ita": "Levante", "spa": "Levante", "pol": "Lewant"},
     ("CYP", "CYN", "SYR", "LBN", "ISR", "PSX", "JOR", "IRQ")),
    ("CAUCASUS", {"us": "Caucasus", "ger": "Kaukasus", "fr": "Caucase", "ita": "Caucaso", "spa": "Cáucaso",
                  "pol": "Kaukaz"},
     ("GEO", "ARM", "AZE", "KAZ")),
]

# countries whose own pieces would cut a sector in two (exclaves): which sector takes them instead
EXCLAVES = {
    # Kaliningrad is Russia's but sits between Poland and Lithuania: one sector must be one piece
    "RUS@kaliningrad": "BALTIC",
}

SECTOR_OF = {c: sid for sid, _n, members in SECTORS for c in members}
