CREATE INDEX CONCURRENTLY ON apogee_drp.exposure_recipe USING BTREE (instrument);
CREATE INDEX CONCURRENTLY ON apogee_drp.exposure_recipe USING BTREE (telescope);
CREATE INDEX CONCURRENTLY ON apogee_drp.exposure_recipe USING BTREE (mjd);
CREATE INDEX CONCURRENTLY ON apogee_drp.exposure_recipe USING BTREE (num);
CREATE INDEX CONCURRENTLY ON apogee_drp.exposure_recipe USING BTREE (apred_vers);
CREATE INDEX CONCURRENTLY ON apogee_drp.exposure_recipe USING BTREE (exptype);
CREATE INDEX CONCURRENTLY ON apogee_drp.exposure_recipe USING BTREE (waveid);
CREATE INDEX CONCURRENTLY ON apogee_drp.exposure_recipe USING BTREE (fluxid);
