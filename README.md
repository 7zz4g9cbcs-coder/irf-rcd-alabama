# IRF Review Choice Demonstration in Alabama: analysis code and extracted data

All inputs are public CMS files. Run from this folder with Python 3 (NumPy, SciPy, pandas):

    python robustness_checks.py      # primary synthetic control (log rate), in-time placebos,
                                     # high-use (regression to the mean) and Medicare Advantage checks
    python paymentrule_comparison.py # payment-rule discharges, payments and stay/discharge ratio vs utilization files

## Data files (semicolon-separated `STATE:value,value,...`)

| File | Content | Source |
|---|---|---|
| irf_stays_state_fy2014_2024.txt | FFS IRF stays (TOT_EPSD_STAY_CNT), FY2014-FY2024, state and national (US) rows | Medicare Post-Acute Care Utilization: IRF by Geography and Provider, data.cms.gov |
| enrollment_state_cy2013_2024.txt | Per year CY2013-CY2024: `A/B` where A = Part A original Medicare beneficiaries / 10 (A_ORGNL_MDCR_BENES) and B = Medicare Advantage and other plans as per mille of total beneficiaries | Medicare Monthly Enrollment (annual rows), data.cms.gov |
| ratesetting_state_fy2022_2024.txt | By SSA/CCN state code: discharges FY2022, FY2023, FY2024, then actual total Medicare payment for the same years | IRF PPS rate-setting files for the FY2024, FY2025 and FY2026 final rules, cms.gov "IRF rules and related files" (codes 67 and 74 = Texas, 71 = Louisiana) |
| irf_stays_state_fy2022_2024.txt | FFS IRF stays FY2022-FY2024 by state (subset of the first file) | as above |

Fiscal-year denominator: FY t = 0.25 x CY(t-1) + 0.75 x CY(t).

## Not included

The scripts for the case-mix index (facility-level rate-setting files), the SNF/home health synthetic control
and the IRF quality-measure comparisons are being re-assembled and will be added before the repository is made public.

## Citation

Manuscript under review: "Universal Medicare Claim Review and Use of Inpatient Rehabilitation and Other Post-Acute Care in Alabama: A Synthetic Control Analysis."
