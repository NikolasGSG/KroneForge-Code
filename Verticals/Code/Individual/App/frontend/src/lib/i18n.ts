import { writable, derived } from 'svelte/store';

const locales = import.meta.glob('../locales/*.json', { eager: true });

export const availableLanguages = [
  { code: 'en', name: 'English' },
  { code: 'es', name: 'Español' },
  { code: 'fr', name: 'Français' },
  { code: 'de', name: 'Deutsch' },
  { code: 'zh', name: '中文 (Simplified)' },
  { code: 'zh-TW', name: '繁體中文 (Traditional)' },
  { code: 'ja', name: '日本語' },
  { code: 'ko', name: '한국어' },
  { code: 'ru', name: 'Русский' },
  { code: 'ar', name: 'العربية' },
  { code: 'pt', name: 'Português' },
  { code: 'hi', name: 'हिन्दी' },
  { code: 'bn', name: 'বাংলা' },
  { code: 'tr', name: 'Türkçe' },
  { code: 'vi', name: 'Tiếng Việt' },
  { code: 'it', name: 'Italiano' },
  { code: 'pl', name: 'Polski' },
  { code: 'nl', name: 'Nederlands' },
  { code: 'th', name: 'ไทย' },
  { code: 'id', name: 'Bahasa Indonesia' },
  { code: 'sv', name: 'Svenska' },
  { code: 'el', name: 'Ελληνικά' },
  { code: 'cs', name: 'Čeština' },
  { code: 'ro', name: 'Română' },
  { code: 'hu', name: 'Magyar' }
];

function getLocaleData(lang: string): Record<string, any> {
  const path = `../locales/${lang}.json`;
  return (locales[path] as { default: Record<string, any> })?.default || {};
}

function resolveKey(dict: Record<string, any>, key: string): string | undefined {
  if (!dict) return undefined;
  if (key in dict && typeof dict[key] === 'string') {
    return dict[key];
  }
  const parts = key.split('.');
  let current: any = dict;
  for (const part of parts) {
    if (current && typeof current === 'object' && part in current) {
      current = current[part];
    } else {
      return undefined;
    }
  }
  return typeof current === 'string' ? current : undefined;
}

const STORAGE_KEY = 'krone_language';
const defaultLang = (typeof window !== 'undefined' && localStorage.getItem(STORAGE_KEY)) 
    ? localStorage.getItem(STORAGE_KEY) 
    : 'en';

export const currentLanguage = writable<string>(defaultLang || 'en');

if (typeof window !== 'undefined') {
  currentLanguage.subscribe(lang => {
    try {
      localStorage.setItem(STORAGE_KEY, lang);
    } catch (e) {
      console.error("Failed to persist language choice:", e);
    }
  });
}

export const t = derived(currentLanguage, ($currentLanguage) => {
  const dictionary = getLocaleData($currentLanguage);
  const enDictionary = $currentLanguage !== 'en' ? getLocaleData('en') : dictionary;
  
  return (key: string, variables?: Record<string, string | number>) => {
    let text = resolveKey(dictionary, key) ?? resolveKey(enDictionary, key) ?? key;
    
    if (variables) {
      for (const [k, v] of Object.entries(variables)) {
        text = text.replaceAll(`{${k}}`, String(v));
      }
    }
    
    return text;
  };
});
