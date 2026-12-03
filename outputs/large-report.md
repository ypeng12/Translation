## Accuracy: gold-text vs raw ASR vs cleaned ASR (chrF++)

| Run | Lang | Gold text | Raw ASR | Cleaned ASR | Cleaning delta | Accuracy ratio | Target ≥ 80% | COMET (cleaned) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| large-pause | es | 51.49 | 48.06 | 48.06 | +0.00 | 93.3% | yes | 0.772 |
| large-pause | fr | 67.74 | 60.48 | 60.48 | +0.00 | 89.3% | yes | 0.786 |
| large-pause | de | 60.54 | 55.55 | 55.55 | +0.00 | 91.8% | yes | 0.780 |
| large-fixed | es | 51.49 | 46.99 | 47.10 | +0.10 | 91.5% | yes | 0.730 |
| large-fixed | fr | 67.74 | 59.17 | 58.46 | -0.71 | 86.3% | yes | 0.735 |
| large-fixed | de | 60.54 | 53.21 | 53.41 | +0.20 | 88.2% | yes | 0.721 |
| large-punct | es | 51.49 | 48.11 | 48.11 | +0.00 | 93.5% | yes | 0.770 |
| large-punct | fr | 67.74 | 60.80 | 60.80 | +0.00 | 89.8% | yes | 0.783 |
| large-punct | de | 60.54 | 55.68 | 55.68 | +0.00 | 92.0% | yes | 0.777 |

## Speed: real-time factor and time per step

| Run | Lang | Audio s | RTF | ASR s | Cleanup s | Translation s | Bottleneck |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| large-pause | es | 375.1 | 0.071 | 11.77 | 0.002 | 13.47 | Translation (53%) |
| large-pause | fr | 375.1 | 0.073 | 11.45 | 0.002 | 14.41 | Translation (56%) |
| large-pause | de | 375.1 | 0.069 | 11.51 | 0.002 | 12.92 | Translation (53%) |
| large-fixed | es | 375.1 | 0.080 | 14.05 | 0.003 | 13.87 | ASR (50%) |
| large-fixed | fr | 375.1 | 0.080 | 13.48 | 0.003 | 14.90 | Translation (53%) |
| large-fixed | de | 375.1 | 0.076 | 13.51 | 0.003 | 13.17 | ASR (51%) |
| large-punct | es | 375.1 | 0.072 | 12.00 | 0.002 | 13.48 | Translation (53%) |
| large-punct | fr | 375.1 | 0.078 | 11.77 | 0.003 | 16.02 | Translation (58%) |
| large-punct | de | 375.1 | 0.083 | 12.68 | 0.003 | 16.86 | Translation (57%) |

## ASR error analysis (names, numbers, negations)

**large-pause**: 28 of 40 recordings have word errors; names: 11, numbers: 5, negations: 2.
- `fleurs-test-1980`: said “one hundred percent” → heard “100%”
- `fleurs-test-1669`: said “chandra shekhar solanki” → heard “shonra shankar solanski”
- `fleurs-test-1915`: said “boda boda motorcycle taxi” → heard “bota bota more a cyclotax heat”
- `fleurs-test-1915`: said “congolese” → heard “it can go these”
- `fleurs-test-1673`: said “thirteen” → heard “13”
- `fleurs-test-1877`: said “cristina” → heard “christina”
- `fleurs-test-1877`: said “de kirchner” → heard “dade kirschner”
- `fleurs-test-1860`: said “said nineteen” → heard “in 19”
- `fleurs-test-1860`: said “were” → heard “work”
- `fleurs-test-1674`: said “in others” → heard “and other”
- `fleurs-test-1675`: said “sie” → heard “c”
- `fleurs-test-1675`: said “begin” → heard “speaking”
- `fleurs-test-1728`: said “or” → heard “∅”
- `fleurs-test-1798`: said “toginet” → heard “tokinet”
- `fleurs-test-1924`: said “giant slalom” → heard “giant's final”
- `fleurs-test-1684`: said “the” → heard “a”
- `fleurs-test-1684`: said “of” → heard “∅”
- `fleurs-test-1684`: said “upolu” → heard “yupolu”
- `fleurs-test-1936`: said “determine” → heard “determining”
- `fleurs-test-1936`: said “there” → heard “it”
- `fleurs-test-1936`: said “in” → heard “and”
- `fleurs-test-1661`: said “cuts” → heard “cut”
- `fleurs-test-1869`: said “there” → heard “it”
- `fleurs-test-1893`: said “littoral mangrove” → heard “latoro mangrel”
- `fleurs-test-1893`: said “km” → heard “kilometers”
- `fleurs-test-1893`: said “mi” → heard “miles”
- `fleurs-test-1735`: said “uppsala” → heard “of all the”
- `fleurs-test-1735`: said “evolved” → heard “involved”
- `fleurs-test-1735`: said “had been believed” → heard “has the ability”
- `fleurs-test-1735`: said “∅” → heard “the”
- `fleurs-test-1735`: said “geospiza” → heard “jos pisa”
- `fleurs-test-1735`: said “geospiza conirostris” → heard “jos pisa corneirosteris”
- `fleurs-test-1996`: said “gourley” → heard “goreley”
- `fleurs-test-1996`: said “eleventh” → heard “11th”
- `fleurs-test-1996`: said “czech” → heard “check”
- `fleurs-test-1996`: said “oldrich jelinek” → heard “aldrich d'lennick”
- `fleurs-test-1996`: said “sixteenth” → heard “16th”
- `fleurs-test-1866`: said “riders wear” → heard “writers wearing”
- `fleurs-test-1742`: said “the” → heard “a”
- `fleurs-test-1977`: said “prides” → heard “brides”
- `fleurs-test-1977`: said “to” → heard “of two”
- `fleurs-test-1977`: said “thirty” → heard “30”
- `fleurs-test-1967`: said “conservatives” → heard “conservative's”
- `fleurs-test-1967`: said “conservative party's” → heard “conservative's party”
- `fleurs-test-1975`: said “city's” → heard “city”
- `fleurs-test-1770`: said “this” → heard “it”
- `fleurs-test-1816`: said “duvall” → heard “devalle”
- `fleurs-test-1816`: said “is” → heard “was”
- `fleurs-test-1816`: said “with” → heard “to”
- `fleurs-test-1901`: said “and” → heard “∅”
- `fleurs-test-1901`: said “in a” → heard “and the”
- `fleurs-test-1820`: said “never” → heard “that we're”
- `fleurs-test-1899`: said “hira” → heard “hera”
- `fleurs-test-1899`: said “noor” → heard “nor”
**large-fixed**: 28 of 40 recordings have word errors; names: 11, numbers: 7, negations: 1.
- `fleurs-test-1980`: said “hundred percent” → heard “100%”
- `fleurs-test-1669`: said “chandra shekhar solanki” → heard “shonra shankar solanski”
- `fleurs-test-1915`: said “boda boda motorcycle taxi” → heard “bota bota more a cyclotax heat”
- `fleurs-test-1915`: said “∅” → heard “5%”
- `fleurs-test-1915`: said “congolese” → heard “it can go these”
- `fleurs-test-1673`: said “thirteen” → heard “13”
- `fleurs-test-1877`: said “cristina” → heard “christina”
- `fleurs-test-1877`: said “de kirchner” → heard “dade kirschner”
- `fleurs-test-1877`: said “candidacy” → heard “kendes see”
- `fleurs-test-1877`: said “31” → heard “for you”
- `fleurs-test-1860`: said “said nineteen” → heard “in 19”
- `fleurs-test-1860`: said “were” → heard “work”
- `fleurs-test-1674`: said “in others” → heard “and other”
- `fleurs-test-1675`: said “sie” → heard “c”
- `fleurs-test-1675`: said “begin” → heard “speaking”
- `fleurs-test-1728`: said “or” → heard “∅”
- `fleurs-test-1798`: said “toginet” → heard “toki at”
- `fleurs-test-1924`: said “giant slalom” → heard “giant's final”
- `fleurs-test-1684`: said “the” → heard “a”
- `fleurs-test-1684`: said “of” → heard “∅”
- `fleurs-test-1684`: said “upolu” → heard “yupolu”
- `fleurs-test-1684`: said “population” → heard “popular”
- `fleurs-test-1936`: said “determine” → heard “determining”
- `fleurs-test-1936`: said “there” → heard “it”
- `fleurs-test-1936`: said “but later said that he” → heard “∅”
- `fleurs-test-1661`: said “cuts” → heard “cut”
- `fleurs-test-1869`: said “there” → heard “it”
- `fleurs-test-1869`: said “escape” → heard “∅”
- `fleurs-test-1893`: said “littoral mangrove” → heard “latoro mangrel”
- `fleurs-test-1893`: said “km” → heard “kilometers”
- `fleurs-test-1893`: said “mi” → heard “miles”
- `fleurs-test-1893`: said “and” → heard “in”
- `fleurs-test-1735`: said “uppsala university” → heard “of all the universities”
- `fleurs-test-1735`: said “evolved” → heard “involved”
- `fleurs-test-1735`: said “had been believed” → heard “has ability”
- `fleurs-test-1735`: said “∅” → heard “the”
- `fleurs-test-1735`: said “geospiza fortes” → heard “just piece of fortress”
- `fleurs-test-1735`: said “finch geospiza conirostris” → heard “bench jospeza corne rosteris”
- `fleurs-test-1996`: said “gourley” → heard “goreley”
- `fleurs-test-1996`: said “eleventh” → heard “11th”
- `fleurs-test-1996`: said “czech” → heard “check”
- `fleurs-test-1996`: said “oldrich jelinek” → heard “aldrich delenic”
- `fleurs-test-1996`: said “sixteenth” → heard “16th”
- `fleurs-test-1866`: said “riders wear” → heard “writers wearing”
- `fleurs-test-1742`: said “the” → heard “a”
- `fleurs-test-1977`: said “prides” → heard “brides”
- `fleurs-test-1977`: said “to” → heard “of two”
- `fleurs-test-1977`: said “thirty” → heard “30”
- `fleurs-test-1967`: said “conservative party's” → heard “conservatives”
- `fleurs-test-1975`: said “city's” → heard “city”
- `fleurs-test-1975`: said “∅” → heard “congratulations”
- `fleurs-test-1770`: said “this” → heard “it”
- `fleurs-test-1816`: said “duvall” → heard “devalle”
- `fleurs-test-1816`: said “is” → heard “was”
- `fleurs-test-1816`: said “with” → heard “to”
- `fleurs-test-1901`: said “and” → heard “∅”
- `fleurs-test-1901`: said “in a” → heard “and the”
- `fleurs-test-1820`: said “never” → heard “that we're”
- `fleurs-test-1899`: said “hira” → heard “hera”
- `fleurs-test-1899`: said “noor” → heard “north”
**large-punct**: 28 of 40 recordings have word errors; names: 11, numbers: 5, negations: 2.
- `fleurs-test-1980`: said “one hundred percent” → heard “100%”
- `fleurs-test-1669`: said “chandra shekhar solanki” → heard “shonra shankar solanski”
- `fleurs-test-1915`: said “boda boda motorcycle taxi” → heard “bota bota more a cyclotax heat”
- `fleurs-test-1915`: said “congolese” → heard “it can go these”
- `fleurs-test-1673`: said “thirteen” → heard “13”
- `fleurs-test-1877`: said “cristina” → heard “christina”
- `fleurs-test-1877`: said “de kirchner” → heard “dade kirschner”
- `fleurs-test-1860`: said “said nineteen” → heard “in 19”
- `fleurs-test-1860`: said “were” → heard “work”
- `fleurs-test-1674`: said “in others” → heard “and other”
- `fleurs-test-1675`: said “sie” → heard “c”
- `fleurs-test-1675`: said “begin” → heard “speaking”
- `fleurs-test-1728`: said “or” → heard “∅”
- `fleurs-test-1798`: said “toginet” → heard “tokinet”
- `fleurs-test-1924`: said “giant slalom” → heard “giant's final”
- `fleurs-test-1684`: said “the” → heard “a”
- `fleurs-test-1684`: said “of” → heard “∅”
- `fleurs-test-1684`: said “upolu” → heard “yupolu”
- `fleurs-test-1936`: said “determine” → heard “determining”
- `fleurs-test-1936`: said “there” → heard “it”
- `fleurs-test-1936`: said “in” → heard “and”
- `fleurs-test-1661`: said “cuts” → heard “cut”
- `fleurs-test-1869`: said “there” → heard “it”
- `fleurs-test-1893`: said “littoral mangrove” → heard “latoro mangrel”
- `fleurs-test-1893`: said “km” → heard “kilometers”
- `fleurs-test-1893`: said “mi” → heard “miles”
- `fleurs-test-1735`: said “uppsala” → heard “of all the”
- `fleurs-test-1735`: said “evolved” → heard “involved”
- `fleurs-test-1735`: said “had been believed” → heard “has the ability”
- `fleurs-test-1735`: said “∅” → heard “the”
- `fleurs-test-1735`: said “geospiza” → heard “jos pisa”
- `fleurs-test-1735`: said “geospiza conirostris” → heard “jos pisa corneirosteris”
- `fleurs-test-1996`: said “gourley” → heard “goreley”
- `fleurs-test-1996`: said “eleventh” → heard “11th”
- `fleurs-test-1996`: said “czech” → heard “check”
- `fleurs-test-1996`: said “oldrich jelinek” → heard “aldrich d'lennick”
- `fleurs-test-1996`: said “sixteenth” → heard “16th”
- `fleurs-test-1866`: said “riders wear” → heard “writers wearing”
- `fleurs-test-1742`: said “the” → heard “a”
- `fleurs-test-1977`: said “prides” → heard “brides”
- `fleurs-test-1977`: said “to” → heard “of two”
- `fleurs-test-1977`: said “thirty” → heard “30”
- `fleurs-test-1967`: said “conservatives” → heard “conservative's”
- `fleurs-test-1967`: said “conservative party's” → heard “conservative's party”
- `fleurs-test-1975`: said “city's” → heard “city”
- `fleurs-test-1770`: said “this” → heard “it”
- `fleurs-test-1816`: said “duvall” → heard “devalle”
- `fleurs-test-1816`: said “is” → heard “was”
- `fleurs-test-1816`: said “with” → heard “to”
- `fleurs-test-1901`: said “and” → heard “∅”
- `fleurs-test-1901`: said “in a” → heard “and the”
- `fleurs-test-1820`: said “never” → heard “that we're”
- `fleurs-test-1899`: said “hira” → heard “hera”
- `fleurs-test-1899`: said “noor” → heard “nor”
