// The Studio keeps its settings on the server it is served from (shared by every browser): drives that change settings clear them at the start
// and the end, so they start from the defaults and leave none behind for the next drive. Clearing stores null; the next page load then takes
// its browser's settings (a fresh profile's defaults) and stores those.
// Asked by the test, not in the page: a static site (Pages, the Space) refuses the POST, and the drives count what the page's console says as errors.
module.exports = async page => {
  await page.request.post(new URL('api/settings/SpawnGen.Settings', page.url()).href, { data: 'null', headers: { 'Content-Type': 'application/json' } }).catch(() => { });
};
