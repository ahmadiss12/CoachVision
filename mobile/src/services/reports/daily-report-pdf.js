import { Platform } from 'react-native';
import * as Print from 'expo-print';
import * as Sharing from 'expo-sharing';
import { getDailyReport } from '../api/reports';
import { buildDailyReportHtml } from './daily-report-html';

export async function exportDailyReportPdf({ date } = {}) {
  const report = await getDailyReport({ date });
  const html = buildDailyReportHtml(report);
  // On web Expo prints the current screen and ignores the report HTML.
  if (Platform.OS === 'web') {
    await printReport(html);
    return { report, printRequested: true };
  }
  const result = await Print.printToFileAsync({ html });

  const canShare = await Sharing.isAvailableAsync();
  if (canShare) {
    await Sharing.shareAsync(result.uri, {
      mimeType: 'application/pdf',
      dialogTitle: 'Share CoachVision daily report',
      UTI: 'com.adobe.pdf',
    });
  }

  return {
    report,
    uri: result.uri,
    shared: canShare,
  };
}

function printReport(html) {
  return new Promise((resolve, reject) => {
    const frame = document.createElement('iframe');
    frame.title = 'Daily workout report';
    frame.style.cssText = 'position:fixed;width:0;height:0;border:0';
    frame.srcdoc = html;
    frame.onload = () => {
      try {
        frame.contentWindow.onafterprint = () => frame.remove();
        frame.contentWindow.print();
        // Some browsers omit afterprint when the print sheet is cancelled.
        setTimeout(() => frame.remove(), 60000);
        resolve();
      } catch (error) {
        frame.remove();
        reject(error);
      }
    };
    document.body.appendChild(frame);
  });
}
