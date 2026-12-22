---
icon: lucide/history
title: "Changelog"
tags:
    - changelog
    - release notes
---

# Changelog

## v1.1.4

**Other Changes**

- Added first and last valid samples to burst info dataclass
- Updated the Sentinel-1 reader to populate burst info with new quantities, when available
  
## v1.1.3

**New Features**

- Adapting TerraSAR-X reader to support PAZ (they share the same format)

**Bug fixes**

- Fixed bug in TerraSAR-X doppler evaluator creation

## v1.1.2

**Bug fixes**

- Fixed bug in Sentinel-1 external orbit reader

## v1.1.1

**Other Changes**

- Added image radiometric quantity to Sentinel-1 L1 channel metadata dataclass

**Bug Fixes**

- Fixed bug in Sentinel-1 L1 noise vector reader

## v1.1.0

**New Features**

- Added reader for GETASSE-30 DEM product

## v1.0.0

First official release.
