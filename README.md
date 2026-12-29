# Total solar eclipse of 12 August 2026: data from Arguedas, Spain

Data and analysis scripts for the paper

> K. Nagainis, S. Ravishankar, A. Razquin, I. Albert, T. Fox, K. Molnár, B. Foing, B. Schmieder, T. Baratashvili, J. Alnis:
> *Multi-instrument, multi-frequency observations of the 12 August 2026 total solar eclipse in Navarra.
> Results of the LUNEX EuroMoonMars early-career team at Arguedas, Spain* (in preparation)

Please cite the paper if you use the data.

**Site:** Ermita de la Virgen del Yugo, Arguedas (42.2065° N, 1.5855° W, 471 m).
**Totality:** 20:28:26 to 20:29:40 CEST (CEST = UTC + 2 h), with the Sun 6.7° above the horizon.

## White light (`whitelight/`)

Images are compressed FITS files (`.fits.fz`, first extension) with solar north up, east to the left, and helioprojective
coordinates in the header. The scale is 1.262 arcsec per pixel; `R_SUN` in the header is the solar radius in pixels.
Pixels without data (saturated, behind the Moon, or outside the field) are NaN; only the background model is also given behind the Moon
and in the saturated area. `tilt_maps.fits.fz` is different: it has five extensions (`ECLIPSE`, `MHD`, `PFSS_GONG`, `PFSS_ADAPT`, `COVERAGE`)
on a grid of position angle and distance from the Sun's centre, described in the headers.

| File | Content |
|---|---|
| `corona_brightness.fits.fz` | Calibrated brightness of the K+F corona in units of the mean solar brightness (Fig. 1a), *B = f (I − I_bg) / C* |
| `corona_count_rate.fits.fz` | Observed count rate *I* (counts per ms) of the combined 1/5, 1/10 and 1/20 s videos |
| `background_model.fits.fz` | Model of the scattered light and sky, *I_bg* (counts per ms) |
| `correction_f.fits.fz` | Correction *f* for differential extinction and the illumination gradient |
| `structure_map.fits.fz` | Structure-enhanced image (Fig. 1b); for display only, not photometric |
| `tilt_maps.fits.fz` | Tilt of the rays from the radial direction against position angle and distance (Fig. 3a–d): eclipse, MHD model, two potential-field models, and the coverage of our image |
| `density_temperature_by_sector.csv` | Electron density and scale-height temperature against distance in six sectors (Fig. 2a, Table 2) |
| `density_temperature_by_position_angle.csv` | The same in bins of position angle, 4° wide and every 2°, so neighbouring bins overlap (Fig. 2b, c) |
| `ray_tilts.csv` | Mean tilt in the north-east and north sectors (Fig. 3e, Table 3), only from pixels that are not affected by the edge of the covered area (Appendix A); a plain average of `tilt_maps.fits.fz` gives larger tilts |
| `ray_tilts_adapt_ensemble.csv` | Mean and scatter of the tilt over the 12 ADAPT maps (Table 3) |
| `plume_tilts.csv`, `plume_fan_fit.json` | Tilt of the plumes in the southern coronal hole and the fits (Fig. 3f) |
| `north_east_ray.csv` | Path of the north-east ray |

*C* = 3.46 counts per ms per 10⁻⁹ solar brightness. The densities have a calibration uncertainty of 15 to 30 per cent. `min` and `max`
columns give the range for different background and F-corona models. Position angles run from solar north through east.
Tilts are positive towards increasing position angle. `T` is the hydrostatic scale-height temperature. Columns with `mhd` come from
the model of Predictive Science Inc., analysed in the same way. The `adapt0` columns use the first of the 12 ADAPT maps.

## Spectra (`spectra/`)

`partial_phase_spectra.csv`: four spectra of the sky light in the early partial phase (Ocean Optics USB4000 with a fibre, 10 ms).
Raw detector counts, including an offset of about 2000 counts. The intensity is not calibrated; use the range from 400 to 870 nm.

## VLF radio (`radio/`)

Recorded with a KiwiSDR 2 and a 45 m wire. Times are CEST.

| File | Content |
|---|---|
| `band_level.csv` | Level of the whole band from 13.25 to 25.25 kHz, every second. The change between 19:33 and 20:08 is local interference |
| `amplitudes.csv` | Amplitudes of DHO38 (Germany), Skelton (UK) and Cutler (USA) every 10 s, corrected for the receiver gain, relative to 19:17–19:23; signal-to-noise ratios and receiver gain. The times of the two level changes (19:33 and 20:07–20:09) and of a short disturbance (21:46–21:49) are left out in Fig. 6b; the jumps of all three signals at 21:46–21:49 are interference |
| `delays.csv` | Phase differences between stations and the extra delay after removing the evening trend; `min` and `max` give the range over 14 choices of the trend. The phase cannot be connected across the gap at 21:07 (column `run`) |

## GNSS (`gnss/`)

One smartphone (Samsung Galaxy S22, single-frequency) on 12 August. Time is in minutes from the eclipse maximum (20:29:02 CEST).

| File | Content |
|---|---|
| `position.csv` | Displacement from the median position 50 to 20 minutes before the maximum, every 30 s |
| `quality_and_tec.csv` | Number of GPS satellites, signal strength, dilution of precision, and a relative measure of the electron content, every minute. The paper uses `relative_vtec_proxy_tecu`, which is `vtec_like_smooth_tecu` minus its median 50 to 20 minutes before the maximum (1 TECU = 10¹⁶ electrons per m²) |
| `window_medians.csv` | Medians in the three time windows used in the paper |

The changes follow the satellite geometry and should not be read as an effect of the ionosphere.

## Figures and code

`python figures/make_figures.py` draws simpler versions of Figs. 1–6 of the paper from these files and writes them to `figures/output/`
(needs numpy, scipy, pandas, matplotlib and astropy).

`code/` holds the main analysis scripts for the white-light and radio data. They are given for reference: they need the raw recordings,
public data, intermediate files and a few helper modules that are not in this repository, and `DATA/...` in the scripts stands for
local folders. The raw recordings are available from the corresponding author on request.

## Other data used in the paper

K-Cor (<https://doi.org/10.5065/D69G5JV8>), Predictive Science Inc. (<https://eclipse.predsci.com/>), GONG and ADAPT magnetograms,
GOES/SUVI, SDO, STEREO, SOHO/LASCO, Solar Orbiter/Metis and AERONET are available from their own archives and are not copied here.
