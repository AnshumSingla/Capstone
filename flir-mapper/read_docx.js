const fs = require('fs');
const xml = fs.readFileSync('d:\\VS\\Capstone\\data collection\\prd\\flir_temp_server\\word\\document.xml', 'utf8');
// Simple regex to extract text content between tags, specifically handling <w:t> tags which contain text in docx
const matches = xml.match(/<w:t[^>]*>(.*?)<\/w:t>/g);
if (matches) {
    const text = matches.map(m => m.replace(/<[^>]+>/g, '')).join('\n');
    fs.writeFileSync('d:\\VS\\Capstone\\data collection\\prd\\flir_temp_server\\output.txt', text, 'utf8');
    console.log("Extracted successfully!");
} else {
    // Fallback: remove all tags
    const text = xml.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim();
    fs.writeFileSync('d:\\VS\\Capstone\\data collection\\prd\\flir_temp_server\\output.txt', text, 'utf8');
    console.log("Done with fallback");
}
