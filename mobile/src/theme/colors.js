// Text colours are checked against every background they sit on (page, cards,
// grey chips, tinted banners) and pass WCAG AA 4.5:1 in both themes.
const darkColors = {
    background: '#101312',
    surface: '#171B19',
    surfaceAlt: '#222823',
    textPrimary: '#F6F7F3',
    textSecondary: '#AEB7B0',
    brand: '#0F766E',
    brandAlt: '#2DD4BF',
    // Text and icons placed on a brandAlt fill.
    onBrandAlt: '#04222B',
    success: '#22C55E',
    warning: '#F59E0B',
    danger: '#F87171',
    // Filled red buttons with white text (4.83:1).
    dangerStrong: '#DC2626',
    info: '#38BDF8',
    border: '#34413B',
    // Outline of text fields: 3:1 against the page and cards.
    fieldBorder: '#66766E',
};
const lightColors = {
    background: '#F7F8F3',
    surface: '#FFFFFF',
    surfaceAlt: '#ECF2EA',
    textPrimary: '#18201C',
    textSecondary: '#58635C',
    brand: '#0F766E',
    brandAlt: '#0F766E',
    onBrandAlt: '#FFFFFF',
    success: '#137438',
    warning: '#A24B07',
    danger: '#B91C1C',
    dangerStrong: '#DC2626',
    info: '#0369A1',
    border: '#CDD8D0',
    fieldBorder: '#84908A',
};
export const colors = darkColors;
export function getThemeColors(mode) {
    return mode === 'light' ? lightColors : darkColors;
}
