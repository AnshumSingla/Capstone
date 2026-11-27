const fs = require('fs');
const path = require('path');
const parser = require('exif-parser');
const { parse } = require('csv-parse/sync');

// Configuration
const CSV_PATH = process.argv[2] || 'C:\\Users\\singl\\Downloads\\flir_patients_local.csv';
const IMAGES_DIR = process.argv[3] || path.join(__dirname, 'images');
const OUTPUT_DIR = path.join(__dirname, 'mapped_images');
const UNMATCHED_CSV = path.join(__dirname, 'unmatched_images.csv');

if (!fs.existsSync(CSV_PATH)) {
    console.error(`\nError: CSV file not found at ${CSV_PATH}`);
    console.error(`Please provide the correct path to your downloaded CSV.`);
    process.exit(1);
}

if (!fs.existsSync(IMAGES_DIR)) {
    fs.mkdirSync(IMAGES_DIR, { recursive: true });
    console.log(`\nI just created an 'images' folder for you at: ${IMAGES_DIR}`);
    console.log(`Please place your FLIR .jpeg photos in that folder and run the script again.`);
    process.exit(0);
}

if (!fs.existsSync(OUTPUT_DIR)) {
    fs.mkdirSync(OUTPUT_DIR, { recursive: true });
}

console.log(`Reading CSV: ${CSV_PATH}`);
console.log(`Scanning Images: ${IMAGES_DIR}`);

// 1. Read and parse CSV
const csvContent = fs.readFileSync(CSV_PATH, 'utf-8');
const records = parse(csvContent, {
    columns: true,
    skip_empty_lines: true
});

records.forEach(r => {
    r.startTime = new Date(r.Session_Start_UTC);
    r.stopTime = new Date(r.Session_Stop_UTC);
});

// 2. Scan images
const images = fs.readdirSync(IMAGES_DIR).filter(file => file.toLowerCase().endsWith('.jpeg') || file.toLowerCase().endsWith('.jpg'));

if (images.length === 0) {
    console.log(`\nNo .jpeg or .jpg images found in the 'images' folder.`);
    console.log(`Please place your FLIR photos inside the 'images' folder and try again.`);
    process.exit(0);
}

let matchedCount = 0;
let unmatchedRecords = [];

images.forEach(filename => {
    const filePath = path.join(IMAGES_DIR, filename);
    const buffer = fs.readFileSync(filePath);
    
    let imageDate = null;
    try {
        const parsed = parser.create(buffer).parse();
        if (parsed.tags && parsed.tags.DateTimeOriginal) {
            // exif-parser assumes the string is UTC, but the camera saves local time.
            // We extract the UTC parts and recreate it as a local Date.
            const wrongUtc = new Date(parsed.tags.DateTimeOriginal * 1000);
            imageDate = new Date(
                wrongUtc.getUTCFullYear(),
                wrongUtc.getUTCMonth(),
                wrongUtc.getUTCDate(),
                wrongUtc.getUTCHours(),
                wrongUtc.getUTCMinutes(),
                wrongUtc.getUTCSeconds()
            );
        }
    } catch (e) {
        console.warn(`Could not read EXIF from ${filename}: ${e.message}`);
    }

    if (!imageDate) {
        const stat = fs.statSync(filePath);
        imageDate = stat.birthtime || stat.mtime;
    }

    // 3. Match against records (+/- 5 seconds buffer)
    let matchedRecord = null;
    const bufferMs = 5000;
    
    for (const r of records) {
        const startBuffer = new Date(r.startTime.getTime() - bufferMs);
        const stopBuffer = new Date(r.stopTime.getTime() + bufferMs);
        
        if (imageDate >= startBuffer && imageDate <= stopBuffer) {
            matchedRecord = r;
            break;
        }
    }

    // 4. Copy to appropriate folder
    if (matchedRecord) {
        const safePatientName = matchedRecord.Patient_Name.replace(/[^a-z0-9]/gi, '_');
        const patientFolder = path.join(OUTPUT_DIR, `${matchedRecord.Record_Number}_${safePatientName}`);
        
        if (!fs.existsSync(patientFolder)) {
            fs.mkdirSync(patientFolder, { recursive: true });
        }
        
        fs.copyFileSync(filePath, path.join(patientFolder, filename));
        matchedCount++;
    } else {
        unmatchedRecords.push({
            Filename: filename,
            Image_Time_UTC: imageDate.toISOString(),
            Status: "No matching session found"
        });
    }
});

// Write unmatched log
if (unmatchedRecords.length > 0) {
    const csvHeader = 'Filename,Image_Time_UTC,Status\n';
    const csvRows = unmatchedRecords.map(r => `"${r.Filename}","${r.Image_Time_UTC}","${r.Status}"`).join('\n');
    fs.writeFileSync(UNMATCHED_CSV, csvHeader + csvRows);
}

console.log(`\n--- Mapping Complete! ---`);
console.log(`Total Images Processed : ${images.length}`);
console.log(`Successfully Matched   : ${matchedCount}`);
console.log(`Unmatched Images       : ${unmatchedRecords.length}`);
if (unmatchedRecords.length > 0) console.log(`(Check unmatched_images.csv for details)`);
console.log(`\nMatched images have been copied into patient folders at: \n${OUTPUT_DIR}`);
