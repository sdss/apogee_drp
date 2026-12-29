/*

APOGEE DRP EXPOSURE_RECIPE information

One row per exposure and reduction version: the calibrations each exposure
uses (the "recipe"), why, and what actually happened.
  - The 2d driver writes the extraction part (psfid, modelpsf, exttype).
  - The calib1d driver writes the calibration part (fluxid, waveid, fpiid,
    lsfid, shift_method) and the reason for each choice.
  - The calib1d tasks' results (shift_used, shift_ok, fpiflux, fpisky,
    calibrated_time) are loaded by the driver's streaming gather.
Rows are updated in place (ingest with onconflict='update' uses the one
UNIQUE constraint below).

See apogee_drp docs/design/ap2d-stage.md, section 4.8.

*/

CREATE TABLE apogee_drp.exposure_recipe (
    PK SERIAL NOT NULL PRIMARY KEY,
    EXPOSURE_PK      text,              --/D apogee_drp.exposure primary key
    NUM              integer,           --/D Exposure number
    MJD              integer,           --/D MJD of the night
    APRED_VERS       text,              --/D Reduction version
    V_APRED          text,              --/D Software version that wrote the row
    INSTRUMENT       text,              --/D apogee-n or apogee-s
    TELESCOPE        text,              --/D apo25m, lco25m or apo1m
    EXPTYPE          text,              --/D Exposure type (OBJECT, ARCLAMP, ...)
    PSFID            integer,           --/D Trace PSF (apPSF) used for extraction
    MODELPSF         text,              --/D Model PSF name, empty if none
    EXTTYPE          smallint,          --/D Extraction type (4 empirical PSF, 5 model PSF)
    FLUXID           integer,           --/D apFlux used
    WAVEID           integer,           --/D Base wavelength solution (DailyWave or apWave)
    FPIID            integer,           --/D apWaveFPI used, 0 if none
    LSFID            integer,           --/D LSF passed to the visit stage
    SHIFT_METHOD     text,              --/D Planned wavelength shift: fpi, sky or none
    SHIFT_USED       text,              --/D Shift actually used: fpi, sky or none
    SHIFT_OK         boolean,           --/D False if the shift failed (unshifted wavelengths)
    FPIFLUX          real,              --/D FPI-fiber flux per read measured on the exposure
    FPISKY           real,              --/D FPI minus sky shift (km/s, median over fibers), when both were fitted
    EXTRACTION_KEY   text,              --/D Hash of the extraction part of the recipe
    CALIBRATION_KEY  text,              --/D Hash of the calibration part of the recipe
    RULE             text,              --/D Rule-table entry that chose the recipe
    REASON           text,              --/D Why each calibration was chosen (e.g. fallback)
    RESOLVED_TIME    timestamp,         --/D When the recipe was resolved
    CALIBRATED_TIME  timestamp,         --/D When the ap1D was written
    STALE            boolean DEFAULT false,  --/D True if the ap1D predates a failed rerun
    CREATED timestamp with time zone DEFAULT now() NOT NULL,
    UNIQUE(APRED_VERS,TELESCOPE,NUM)
);
