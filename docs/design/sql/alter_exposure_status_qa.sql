/*

Add the exposure QA check to apogee_drp.exposure_status.

The ap3d task runs the QA check for its exposure type and writes it to the
ap2D header; the 3d driver's streaming gather loads it into the AP3D rows.
The bits are the same for every type (plan/check.py):
  0 no 3D/raw file, 1 fewer than 3 reads, 2 wrong gang state,
  3 wrong shutter state, 4 flux out of range for the type.

exposure_status stays append-only (no UNIQUE constraint, as today);
readers take the latest row (CHECKTIME) per num, telescope, apred_vers,
proctype.

Safe to run more than once (IF NOT EXISTS).  Also add the three columns to
apogee_drp_exposure_status.sql so a new table gets them:

    QA_MASK     integer,  --/D QA bitmask (0 = passed)
    QA_FLUX     real,     --/D The type's flux metric per read used for bit 4
    QA_OKAY     boolean,  --/D QA_MASK == 0

*/

ALTER TABLE apogee_drp.exposure_status ADD COLUMN IF NOT EXISTS QA_MASK integer;
ALTER TABLE apogee_drp.exposure_status ADD COLUMN IF NOT EXISTS QA_FLUX real;
ALTER TABLE apogee_drp.exposure_status ADD COLUMN IF NOT EXISTS QA_OKAY boolean;

CREATE INDEX CONCURRENTLY IF NOT EXISTS exposure_status_qa_okay_idx
    ON apogee_drp.exposure_status USING BTREE (qa_okay);
