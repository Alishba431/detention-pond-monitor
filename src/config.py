"""Shared constants for the detention pond project."""

# Fill in your Google Cloud project ID after registering it for Earth Engine.
GEE_PROJECT = "YOUR-GEE-PROJECT-ID"

# Study area: Milwaukee, Waukesha and Ozaukee counties (WI)
COUNTIES = ["Milwaukee County, Wisconsin", "Waukesha County, Wisconsin", "Ozaukee County, Wisconsin"]
MILWAUKEE_CENTER = (-87.9065, 43.0389)  # lon, lat

# Imagery
NAIP_COLLECTION = "USDA/NAIP/DOQQ"
NAIP_BANDS = ["R", "G", "B", "N"]
EXPORT_SCALE_M = 1.0
POND_BUFFER_M = 25
PATCH_SIZE = 128

# Projected CRS for area calculations (NAD83 / UTM zone 16N)
UTM_CRS = "EPSG:26916"

# Drive folder for Earth Engine exports
DRIVE_FOLDER = "pond_project"

# Segmentation classes
CLASSES = {0: "bare_other", 1: "water", 2: "vegetation"}
