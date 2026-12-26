"""Run in normal and optimized Python. Every corrupted input is a disposable fixture."""
import csv
import sys
import unittest
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from verify_uci import EXTRA, FIELDS, compare


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.base = ROOT / "results" / "uci_tests" / uuid4().hex
        folder = self.base / "raw/uci"
        folder.mkdir(parents=True)
        self.csv = self.base / "kidney_disease.csv"
        # Synthetic data with the same shape, label totals and missing count.
        records = [",".join(["id", *FIELDS])]
        for i in range(400):
            blanks = 3 if i < 212 else 2
            fields = [str(i), str(i+1)] + ["?"]*blanks + ["0"]*(23-blanks)
            records.append(",".join(fields + ["ckd" if i < 250 else "notckd"]))
        self.original = "\n".join(records).encode()
        self.csv.write_bytes(self.original)
        self.arff = folder / "chronic_kidney_disease.arff"
        self.second = folder / "chronic_kidney_disease_full.arff"
        # Construct the ARFF fixture even for installations with only the ten CSVs.
        text = "".join(f"@attribute '{field}' string\n" for field in FIELDS) + "@data\n"
        with self.csv.open(encoding="utf-8-sig", newline="") as f:
            source = csv.reader(f)
            next(source)
            for i, row in enumerate(source, 1):
                fields = [v.strip() or "?" for v in row[1:]]
                if i in EXTRA:
                    fields.insert(EXTRA[i], "")
                text += ",".join(fields) + "\n"
        self.text = text
        self.arff.write_text(text, encoding="latin1")
        self.second.write_text(text, encoding="latin1")

    def test_valid_fixture_and_missing_file(self):
        self.assertEqual(len(compare(self.base)["official"]), 2)
        self.second.rename(self.second.with_suffix(".missing"))
        with self.assertRaisesRegex(ValueError, "both official"):
            compare(self.base)

    def test_invalid_csv_header_identifier_width_count_and_label(self):
        lines = self.original.decode("utf-8-sig").splitlines()
        for index, replacement in [(0, lines[0].replace("id", "index")), (1, lines[2]),
                                   (1, lines[1]+","), (1, lines[1].replace("ckd", "other")),
                                   (1, "0,NaN,"+lines[1].split(",", 2)[2]), (-1, None)]:
            bad = lines.copy()
            if replacement is None:
                bad.pop()
            else:
                bad[index] = replacement
            with self.subTest(index=index), self.assertRaises(ValueError):
                self.csv.write_text("\n".join(bad), encoding="utf-8")
                compare(self.base)

    def test_invalid_arff_structure_delimiters_and_cells(self):
        head, data = self.text.split("@data\n")
        lines = data.splitlines()
        for i in EXTRA:
            fields = lines[i-1].split(",")
            fields[EXTRA[i]] = "99"
            with self.subTest(row=i), self.assertRaisesRegex(ValueError, "delimiter"):
                bad = lines.copy()
                bad[i-1] = ",".join(fields)
                self.arff.write_text(head+"@data\n"+"\n".join(bad), encoding="latin1")
                compare(self.base)
        for bad in (self.text.replace("'age'", "'id'"), self.text.replace("@data", "DATA"),
                    self.text.replace("@data\n", "@data\nbad\n"), self.text.replace("?", "1", 1),
                    head+"@data\n"+"\n".join(lines[:-1]),
                    head+"@data\n"+"\n".join([lines[1], lines[0], *lines[2:]])):
            with self.subTest(length=len(bad)), self.assertRaises(ValueError):
                self.arff.write_text(bad, encoding="latin1")
                compare(self.base)
