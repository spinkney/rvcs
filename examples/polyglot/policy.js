const fs = require("node:fs");
let bit = Number(fs.readFileSync(0, "utf8"));
bit ^= 1;
bit ^= 1;
process.stdout.write(String(bit));
