suppressMessages(library(data.table))
e <- new.env(); load("/mnt/disks/gse311112/niche_transfer/external/nsclc/giotto/Processed Data Giotto Object/SMI_Giotto_Object.RData", envir = e); o <- get("gem", e)
cm <- attr(o, "cell_metadata")$rna; keep <- cm[, .(cell_ID, fov, Run_Tissue_name, tissue, patient, cell_type, niche, remove_flagged_cells, totalcounts, prop_tumor_in_100_neighbors)]
keep[, cell_num := as.integer(sub("^c_[0-9]+_[0-9]+_", "", cell_ID))]; fwrite(keep, "/mnt/disks/gse311112/niche_transfer/external/nsclc/giotto_labels.csv")
sl <- attr(o, "spatial_locs"); cat("spatial_locs class:", class(sl), "\n"); if (is.list(sl)) { str(sl, max.level = 2, give.attr = FALSE) } else str(sl)
cat("samples:\n"); print(keep[, .N, by = .(Run_Tissue_name, patient)]); cat("cell types (all samples):\n"); print(keep[, .N, by = cell_type][order(-N)])
