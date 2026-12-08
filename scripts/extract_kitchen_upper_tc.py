"""Extract the same-test four-upper-thermocouple observation on the 2018 NFRL kitchen fire clock.

No FireWorld outputs or target temperatures are used to align or scale the measurements.
Only the four raw channels and the official aggregate are retained (1 s experimental sampling).
"""
import argparse
import csv
from datetime import datetime
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import re
from urllib.request import urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile


ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/validation/fire_comparison_videos_v1/kitchen_fireworld"
SOURCE="https://www.nist.gov/system/files/documents/2019/02/21/phase2_shearwall_data.zip"
ZIP_SHA="ffd7b5569d16c85b28a7683dc70e16d1dcaaf1961891a14fbd4c5b453033eb2f"
BOOK="7-17-2018-firewood-OSB_Kitchen_2-PrelimReport.xlsx"
BOOK_SHA="f5122d6230266fb3a1e1df379d36edb94aecd0ca6fd923b788cdbf8ccc490f3e"
FCD="https://www.nist.gov/el/fcd/kitchen-room-fire/kitchen-room-fire"
TC=("TC_N1","TC_N2","TC_S1","TC_S2")
# Independent FCD video event chart, Table 4 (minutes after burner/stovetop ignition).
FCD_MIN=(0.,9.47,12.63,17.52,26.87,43.33,53.18,63.32,68.08,80.63,83.08)
FCD_EVENT=("Ignition","VR cam start","smoke alarm activation","Pan Ignition","flashover",
           "osb fire inside wall","external osb Ignition","wall osb collapse","more osb collapse",
           "start water suppression","Fire Out")


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def read_rows(book,strings,n):
    xml=ET.fromstring(book.read(f"xl/worksheets/sheet{n}.xml"))
    for row in xml.findall(".//{*}row"):
        result={}
        for cell in row:
            col=re.match(r"[A-Z]+",cell.get("r"))[0]
            value=cell.findtext("{*}v")
            result[col]=strings[int(value)] if cell.get("t")=="s" and value is not None else value
        yield result


def extract(buf,out):
    if sha(buf)!=ZIP_SHA: raise ValueError("NIST ZIP hash mismatch")
    with ZipFile(BytesIO(buf)) as archive:
        payload=archive.read(BOOK)
    if sha(payload)!=BOOK_SHA: raise ValueError("NIST workbook hash mismatch")
    with ZipFile(BytesIO(payload)) as book:
        strings=["".join(e.itertext()) for e in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        sheets=[e.get("name") for e in ET.fromstring(book.read("xl/workbook.xml")).findall(".//{*}sheet")]
        if sheets[4:]!=["Scaled Data","User Events"]: raise ValueError(sheets)
        rows=list(read_rows(book,strings,5));events=list(read_rows(book,strings,6))[1:]
        channels={c["C"]:c for c in read_rows(book,strings,2) if c.get("C") in TC}
        if not any("TC_AveULT = average(TC_N1[i],TC_N2[i],TC_S1[i],TC_S2[i])"==v for v in strings):
            raise ValueError("Unexpected TC_AveULT definition")
    if len(events)!=11 or events[0]["E"]!="burner ignition": raise ValueError("Unexpected ignition marker")
    ignition=int(events[0]["B"]); epoch=float(events[0]["D"])
    # Asset's numeric ID is NOT the literal UTC epoch of the EDT time printed on the FCD
    # page. Do not rely on this independent clock. Use the relative event checks below.
    wall_start_epoch=datetime.fromisoformat("2018-07-17T09:05:48-04:00").timestamp()
    aligned_events=[]
    for r,minute,desc in zip(events,FCD_MIN,FCD_EVENT):
        t=int(r["B"])-ignition
        diff=round(t-minute*60,6)
        if abs(diff)>.31: raise ValueError((desc,diff))
        aligned_events.append(dict(fcd_label=desc,workbook_label=r["E"],fcd_min=minute,daq_aligned_s=t,
                                   ntp_epoch_s=float(r["D"]),difference_s=diff))
    cols={re.sub(r"^[0-9]+: ","",v).split(" (°C)")[0]:k for k,v in rows[0].items() if v and v.endswith(" (°C)")}
    colnames=["time_s","measured_c",*TC,"quality_valid","workbook_elapsed_s","ntp_epoch_s"]
    out.mkdir(parents=True,exist_ok=True)
    assembled=[];max_rounding=0.;n_trailing=0
    for r in rows[1:]:
        if r.get("C") is None:
            if any(r.get(cols[k]) is not None for k in (*TC,"TC_AveULT")):
                raise ValueError("measurement row with missing clock")
            n_trailing+=1; continue
        tt=int(r["C"]);t=tt-ignition
        values=[float(r[cols[k]]) for k in TC];obs=float(r[cols["TC_AveULT"]])
        valid=all(math.isfinite(v) and 0<=v<=1400 for v in (*values,obs))
        if valid:
            rounded_error=abs(obs-sum(values)/4);max_rounding=max(max_rounding,rounded_error)
            if rounded_error>.10001: raise ValueError(("four-sensor mismatch",tt,rounded_error))
        assembled.append([t,obs,*values,int(valid),tt,r["B"]])
    if [r[0] for r in assembled]!=list(range(-217,5170)) or n_trailing!=1:
        raise ValueError("Unexpected measurement coverage")
    with (out/"measured_upper_tc.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(colnames);w.writerows(assembled)
    m=dict(measurement="Recorded TC_AveULT: average top two sheathed thermocouples on each of north "
           "and south trees. Model may be compared as nominal gas temperature at these four coordinates; "
           "the logged thermocouples are not a camera or an exact gas temperature standard.",
           source_url=SOURCE,zip_sha256=ZIP_SHA,workbook_member=BOOK,workbook_sha256=BOOK_SHA,
           report="https://doi.org/10.6028/NIST.TN.2038",report_section="Kitchen-specific section 2.5.3, Figures 48 and 49",
           channel_descriptions={k:channels[k]["B"] for k in TC},time_reference_fcd=FCD,
           fcd_first_sample_time_s=-257,fcd_start_edt="2018-07-17T09:05:48-04:00",fcd_printed_start_as_utc_epoch_s=wall_start_epoch,
           workbook_ignition_epoch_s=epoch,workbook_ignition_elapsed_s=ignition,
           map="t_s = Scaled Data.Time(s) - 217. Origin is 'burner ignition', NOT 'Pan oil fire Ignition'. "
           "No alignment against a thermal peak. Logged event descriptions differ slightly between instruments.",
           clock_check="Sampled every 1 s; FCD event table rounds to hundredths of a minute. Relative event checks, "
           "not absolute wall clocks, confirm nominal registration, not subsecond physical simultaneity. "
           "Asset numeric ID +257 s approximately equals workbook NTP ignition but ID differs by four hours "
           "from the literal timestamp of the FCD page's printed acquisition-start EDT; do not infer absolute UTC alignment.",
           events=aligned_events,rows=len(assembled),range_s=[assembled[0][0],assembled[-1][0]],quality_valid=sum(r[6] for r in assembled),
           aggregate_recorded_precision_c=0.1,max_deviation_of_rounded_four_inputs_c=max_rounding,
           clock_only_trailing_rows_removed=n_trailing,sha256=sha((out/"measured_upper_tc.csv").read_bytes()))
    (out/"measured_upper_tc_source.json").write_text(json.dumps(m,indent=2,ensure_ascii=False)+"\n")
    return m


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive",type=Path,help="Optional pinned local NIST ZIP; otherwise download from NIST")
    ap.add_argument("--out",type=Path,default=OUT)
    a=ap.parse_args()
    if a.archive: data=a.archive.read_bytes()
    else:
        with urlopen(SOURCE,timeout=90) as response: data=response.read(70_000_001)
    found=extract(data,a.out); print(f"{found['rows']} measured points, valid {found['quality_valid']}, range {found['range_s']} s")
