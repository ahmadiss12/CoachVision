// Phones type numbers differently: "72,5" and "72.5" both mean 72.5, and an
// Arabic keyboard has its own digits and decimal sign.

/** The same text with the digits 0-9 and a dot as the decimal sign. */
export function toPlainDigits(text) {
    return String(text ?? '')
        .replace(/[\u0660-\u0669]/g, (digit) => String(digit.charCodeAt(0) - 0x0660))
        .replace(/[\u06f0-\u06f9]/g, (digit) => String(digit.charCodeAt(0) - 0x06f0))
        .replace(/[,\u066b]/g, '.');
}
