import * as WebBrowser from 'expo-web-browser';
import { Alert } from 'react-native';
import { apiConfig } from './api/config';

// Public pages on the CoachVision website. Google Play requires the privacy
// policy to be reachable from inside the app, not only from the store listing.
export const LEGAL_PAGES = {
  privacy: '/privacy',
  terms: '/terms',
  deleteAccount: '/delete-account',
};

export async function openLegalPage(path) {
  const url = `${apiConfig.webDashboardUrl}${path}`;
  try {
    await WebBrowser.openBrowserAsync(url);
  } catch {
    Alert.alert('Could not open', `Visit ${url} in your browser.`);
  }
}
