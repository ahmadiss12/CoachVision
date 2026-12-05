/**
 * Pass as `dangerouslySingular` on a Stack.Screen so a quick double tap
 * can't open the same page twice. Opening a page that is already in the
 * stack with the same params brings that copy to the top instead of adding
 * another. Different params (another client's workout, say) still open a
 * new page.
 */
export function oneCopy(name, params) {
    return name + JSON.stringify(params ?? {});
}
