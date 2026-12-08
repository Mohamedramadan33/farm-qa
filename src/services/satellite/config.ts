import detectionConfigJson from '../../../config/detection.config.json';
import type { TreeClassName } from '../../types/qa';

export interface DetectionConfig {
  version: string;
  classes: TreeClassName[];
  aiModelConfThresh: number;
  confIntervalDelta: number;
  sahiTileSize: number;
  sahiOverlap: number;
  highResTileSize: number;
  highResOverlap: number;
  highAccuracyTileSize: number;
  highAccuracyOverlap: number;
  nmsIouThresh: number;
  wbfIouThresh: number;
  classAwareNms: boolean;
  crossClassSuppressionIou: number;
  minCastShadowDrop: number;
  minWatershedCircularity: number;
  minCrownDiamM: number;
  maxCrownDiamM: number;
  cropSheetAreaM2: number;
  minCrownSpacingM: number;
  smallCrownPxRange: [number, number];
  fallbackImgSz: number;
}

export const DETECTION_CONFIG: DetectionConfig = {
  version: detectionConfigJson.version,
  classes: detectionConfigJson.classes as TreeClassName[],
  aiModelConfThresh: detectionConfigJson.aiModelConfThresh,
  confIntervalDelta: detectionConfigJson.confIntervalDelta,
  sahiTileSize: detectionConfigJson.sahiTileSize,
  sahiOverlap: detectionConfigJson.sahiOverlap,
  highResTileSize: detectionConfigJson.highResTileSize ?? 288,
  highResOverlap: detectionConfigJson.highResOverlap ?? 0.4,
  highAccuracyTileSize: detectionConfigJson.highAccuracyTileSize ?? 288,
  highAccuracyOverlap: detectionConfigJson.highAccuracyOverlap ?? 0.4,
  nmsIouThresh: detectionConfigJson.nmsIouThresh,
  wbfIouThresh: detectionConfigJson.wbfIouThresh ?? 0.42,
  classAwareNms: detectionConfigJson.classAwareNms,
  crossClassSuppressionIou: detectionConfigJson.crossClassSuppressionIou,
  minCastShadowDrop: detectionConfigJson.minCastShadowDrop,
  minWatershedCircularity: detectionConfigJson.minWatershedCircularity,
  minCrownDiamM: detectionConfigJson.minCrownDiamM,
  maxCrownDiamM: detectionConfigJson.maxCrownDiamM,
  cropSheetAreaM2: detectionConfigJson.cropSheetAreaM2,
  minCrownSpacingM: detectionConfigJson.minCrownSpacingM,
  smallCrownPxRange: detectionConfigJson.smallCrownPxRange as [number, number],
  fallbackImgSz: detectionConfigJson.fallbackImgSz,
};

export const TREE_CLASSES: TreeClassName[] = DETECTION_CONFIG.classes;

// The auditor session is held in an HttpOnly cookie, so the browser attaches it
// to every same-origin request automatically. Mutations only need the request
// header the server checks to block cross-site form posts.
export const CSRF_HEADER = 'x-fq-request';

export function getDetectionAuthHeaders(): Record<string, string> {
  return { [CSRF_HEADER]: '1' };
}
